# rlx-models

Concrete model graph builders + weight loaders for RLX — the "what actually runs" layer.

**[278 model families](MODELS.md)** across 17 categories — language & multimodal LLMs, vision, speech (ASR/TTS), audio codecs, and more — each a standalone crate under `crates/`. See **[MODELS.md](MODELS.md)** for the complete catalog with per-model backend support.

Standalone repo: [github.com/MIT-RLX/rlx-models](https://github.com/MIT-RLX/rlx-models). Clone next to [`rlx`](https://github.com/MIT-RLX/rlx):

```text
rlx-workspace/
  rlx/          # github.com/MIT-RLX/rlx
  rlx-models/   # github.com/MIT-RLX/rlx-models
```

```bash
git clone https://github.com/MIT-RLX/rlx.git
git clone https://github.com/MIT-RLX/rlx-models.git
cd rlx-models && cargo test -p rlx-models
```

The RLX monorepo lists `../rlx-models/crates/rlx-models` as a workspace member; you can also run `cd rlx && cargo test -p rlx-models` there.

Agent-oriented quick reference: [AGENTS.md](AGENTS.md).

## Contents

- [Model catalog](#model-catalog)
- [Architecture](#architecture)
- [Running models](#running-models)
- [What's here](#whats-here)
- [Text-to-speech (TTS)](#text-to-speech-tts)
- [Install](#install)
- [Quickstart — embeddings](#quickstart--embeddings)
- [High-level runner API](#high-level-runner-api)
- [Adding a new model](#adding-a-new-model)
- [Interpretability — the Jacobian lens](#interpretability--the-jacobian-lens)
- [Compile profiles](#compile-profiles-tier-1)
- [Settings (`RLX_*`)](#settings-rlx_)
- [Qwen3](#qwen3)
- [MiniCPM5](#minicpm5)
- [Qwen3-TTS](#qwen3-tts)
- [Voxtral TTS](#voxtral-tts)
- [VAD (Earshot + Silero)](#vad-earshot--silero)
- [Wake-word](#wake-word)
- [Build and test](#build-and-test)
- [Publishing (crates.io)](#publishing-cratesio)
- [Status](#status)
- [Gotchas](#gotchas)
- [Per-crate READMEs](#per-crate-readmes)
- [License](#license)

## Model catalog

This workspace ships **278 model families** (one crate per architecture), plus 6 training crates and shared infrastructure. Highlights:

- **55 language models** — Qwen3 / 3.5 / 3.6 / 3.8 / 3.8-Flash-Next, Qwen4-35B-A3B, Llama 3.2 / 4, Gemma, DeepSeek-V3 / V4 / V4.1, GLM-4.x / GLM-5.3, Mistral Large 4, MiniMax, Jamba, Mamba, Phi, gpt-oss, Ling 3.0, Motif-3, MiniCPM5 / MiniCPM-SALA, Recursive Flint, ZAYA, Dory 2.0 / 1.0, Marlin-4B-Dory, Muse Glimmer / Spark, LastKV, Voltron Mini, GPT-2 / OPT, T5, BART, Laguna, Bonsai, TinyLlama, NLLB-200, … including three **diffusion LMs** (DiffusionGemma, LLaDA2, FLUNG flow-map) and speculative-decoding drafters (EAGLE3, DFlash).
- **17 vision-language / omni** — Fara1.5, Qwen2.5-VL, Qwen3-VL, MiniCPM-V, Molmo3, Llama-3.2-Vision, Llama 4, Florence-2, LocateAnything, Kimi-K3, Nemotron-Omni, Inkling-2-Mini, LFM3-Audio, …
- **20 vision** encoders / detection / segmentation / matting / 3D — DINOv2 / v3, SigLIP 2, V-JEPA 2, SAM 1 / 2 / 3, Grounding DINO, BiRefNet, Depth Pro 2, Depth Anything, SegFormer, CLIP, timm classifiers, LoopMap structure-from-motion, OrthoSLAM aerial localization, NeuralHash, YuNet — plus **5 biomedical** (incl. Carbon DNA LMs), **10 embedding** (incl. EmbeddingGemma, jina-v5, WeMM-Embedding-Omni, DeBERTa-v2 / v3), and **18 image / video / 3D generation** models (FLUX.1, FLUX.2, FLUX 3 Image Klein, Stable Diffusion XL, Z-Image-Turbo, Qwen-Image 2.1, Krea 2, MOSS-Image, Wan 2.1 / 2.2, Open Genmoji, TRELLIS.2, DeepDream, super-resolution, learned TAA, a Monte-Carlo render denoiser, Diamond Maps reward alignment, Adaptive FGD, SVReg).
- **5 time-series** forecasters — Google TimesFM-3, Mistral Timestral, Amazon Chronos, Kronos, plus a NARMA-10 / echo-state-network parity baseline.
- **22 ASR** (incl. Cohere Transcribe 2, Odesa-1 Pro, and the 17 MB Earlybird for browsers and phones) and **53 TTS / speech-LM** models, **13 neural audio codecs**, **4 music / audio generation** (incl. Magenta RealTime 3 live accompaniment), and **37 speech front-end / wake-word / DSP** crates (TEN-VAD and DPDFNet down to bare-metal RISC-V and FPGA), plus voice conversion, source separation, OCR, and robotics (VLA).

### New in this release

Each checked against a reference implementation; what was run, on which backends, and the numbers are in the crate README.

| Crate | Model |
|---|---|
| [`rlx-magenta-rt`](crates/rlx-magenta-rt/README.md) | Magenta RealTime 3: MusicCoCa style tokens (read from the release's TFLite files), SpectroStream codec, the 2.3 B depthformer streamed per 40 ms frame — text → music and role-conditioned accompaniment |
| [`rlx-odesa`](crates/rlx-odesa/README.md) | Odesa-1 Pro speech-to-text (Whisper-large-v3 encoder + Gemma-4-26B-A4B) |
| [`rlx-wemm`](crates/rlx-wemm/README.md) | WeMM-Embedding-Omni 0.9B–9B text embeddings |
| [`rlx-molmo3`](crates/rlx-molmo3/README.md) | Molmo3 4B / 8B text prompts |
| [`rlx-flung`](crates/rlx-flung/README.md) | FLUNG flow-map text diffusion (8B) |
| [`rlx-zaya`](crates/rlx-zaya/README.md) | ZAYA1-8B / ZAYA1.5-8B-Diffusion (autoregressive) |
| [`rlx-marlin`](crates/rlx-marlin/README.md) | Marlin-4B-Dory: the Dory 2.0 looped hybrid with bounded silent reasoning (Marlin-4B GGUF runs on `rlx-qwen35`) |
| [`rlx-muse`](crates/rlx-muse/README.md) | Meta Muse: Glimmer 30B (1.0, 1.5) and Spark Open 816B-A42B with images, video, audio and paged experts |
| [`rlx-lastkv`](crates/rlx-lastkv/README.md) | LastKV: an 8B language model, novel-view synthesis and causal Wan 2.1 video sharing the final layer's KV cache |
| [`rlx-dory`](crates/rlx-dory/README.md), [`rlx-muse-glimmer`](crates/rlx-muse-glimmer/README.md) | Nemotron Labs Dory 2.0 / 1.0 with 1 to 4 loops per request and packed GGUF; Muse Glimmer 30B from text GGUF + mmproj (CPU only so far) |
| [`rlx-z-image`](crates/rlx-z-image/README.md), [`rlx-qwen-image`](crates/rlx-qwen-image/README.md), [`rlx-sdxl`](crates/rlx-sdxl/README.md), [`rlx-krea2`](crates/rlx-krea2/README.md), [`rlx-moss-image`](crates/rlx-moss-image/README.md), [`rlx-wan`](crates/rlx-wan/README.md) | Image and video generation: Z-Image-Turbo, Qwen-Image 2.1, Stable Diffusion XL, Krea 2, MOSS-Image, Wan 2.1 / 2.2 (CPU only so far) |
| [`rlx-gpt2`](crates/rlx-gpt2/README.md), [`rlx-t5`](crates/rlx-t5/README.md), [`rlx-bart`](crates/rlx-bart/README.md), [`rlx-text-encoders`](crates/rlx-text-encoders/README.md) | GPT-2 / OPT, the T5 family, BART / mBART, and MPNet / DistilBERT / ModernBERT / GTE encoders (CPU only so far) |
| [`rlx-clip`](crates/rlx-clip/README.md), [`rlx-openclip`](crates/rlx-openclip/README.md), [`rlx-timm`](crates/rlx-timm/README.md), [`rlx-depth-anything`](crates/rlx-depth-anything/README.md), [`rlx-segformer`](crates/rlx-segformer/README.md) | CLIP and OpenCLIP, ViT / ResNet / EfficientNetV2 classifiers, Depth Anything, SegFormer (CPU only so far) |
| [`rlx-chronos`](crates/rlx-chronos/README.md), [`rlx-kronos`](crates/rlx-kronos/README.md) | Chronos-Bolt / Chronos-2 and Kronos candlestick forecasting (CPU only so far) |
| [`rlx-ast`](crates/rlx-ast/README.md), [`rlx-clap`](crates/rlx-clap/README.md) | Audio Spectrogram Transformer and CLAP sound classification (CPU only so far) |
| [`rlx-speech`](crates/rlx-speech/README.md) | Ten small ASR / TTS models behind one interface for browsers and phones: Earlybird, TinyASR, tiny-voca, Paradee, Phonon, miskal, Kirinki, chibi-tts, Caramel-2, ZONOS3-Mini |
| [`rlx-voltron`](crates/rlx-voltron/README.md) | Voltron Mini: LFM3-1.7B + conditional n-gram memory |
| [`rlx-inkling`](crates/rlx-inkling/README.md) | Inkling-2-Mini(-Base) and Majorana-1 (1.716 bpw) |
| [`rlx-orthoslam`](crates/rlx-orthoslam/README.md), [`rlx-taa`](crates/rlx-taa/README.md) | OrthoSLAM aerial localization; learned temporal anti-aliasing |

Also fixed this cycle: four silent Gemma 4 errors (proportional RoPE pairing, `gemma4_text` configs, MoE gating, sliding/full RoPE tables), DeepSeek-V4.1 speculative decoding's draft window, f64 serving loops on every backend, and Qwen3 decoding on MLX — see [CHANGELOG.md](CHANGELOG.md).

See **[MODELS.md](MODELS.md)** for the complete list — every model, its crate, a one-line description, and the backends it supports (CPU · Metal · MLX · CUDA · ROCm · wgpu · Vulkan).

## Architecture

This repo is a **Cargo workspace**: one library crate per model family under `crates/`, plus shared infrastructure. The `rlx-models` package is a thin **facade** that re-exports historical paths (`rlx_models::qwen3`, `rlx_models::sam`, …).

```text
rlx-models/
├── Cargo.toml              # workspace members + [workspace.dependencies]
├── justfile                # shortcuts (optional)
├── crates/
│   ├── rlx-models-core/    # config, weight_map, flow_bridge (package `rlx-core`)
│   ├── rlx-ssm/            # SSM flow stages + custom ops (Mamba, LFM, …)
│   ├── rlx-cli/            # shared CLI + rlx-inspect
│   ├── rlx-<model>/        # one crate per family
│   └── rlx-models/         # facade + optional rlx-run multiplexer
└── crates/rlx-models/examples/   # integration templates
```

### Crates

The table below highlights shared infrastructure and a selection of model crates; for the **complete** model list (all 278 families, with backends) see **[MODELS.md](MODELS.md)**.

| Crate | Model / role |
|---|---|
| `rlx-models-core` (`rlx-core`) | config, `weight_map`, `weight_loader`, `flow_bridge`, `flow_util` |
| `rlx-ssm` | SSM flow stages (`MambaScanStage`, decode-step custom ops) |
| `rlx-mamba` | Mamba1 block + multi-backend driver |
| `rlx-bert` | BERT |
| `rlx-nomic` | NomicBERT |
| `rlx-vision` | NomicVision |
| `rlx-dinov2` | DINOv2 |
| [`rlx-dinov3`](crates/rlx-dinov3/README.md) | DINOv3 ViT (2-D axial RoPE, registers, LayerScale, optional gated MLP) |
| [`rlx-depth-pro2`](crates/rlx-depth-pro2/README.md) | Apple Depth Pro 2 metric monocular depth — photos, clips, video (S/B/L/H + focal estimator) |
| [`rlx-loopmap`](crates/rlx-loopmap/README.md) | Meta LoopMap structure-from-motion — looped VGGT-Ω with adaptive stopping, incremental / merged reconstruction, random-depth detached training |
| [`rlx-trellis2`](crates/rlx-trellis2/README.md) | TRELLIS.2-4B image→3D (flow DiTs + sparse VAEs + dual-grid mesh) |
| [`rlx-minimax-h3`](crates/rlx-minimax-h3/README.md) | MiniMax-H3 (Hailuo 3.0) omni-modal video+audio generation (joint 33B flow DiT) |
| [`rlx-z-image`](crates/rlx-z-image/README.md) | Z-Image-Turbo text-to-image in 8 steps |
| [`rlx-qwen-image`](crates/rlx-qwen-image/README.md) | Qwen-Image 2.1 text-to-image and picture editing with transparency |
| [`rlx-moss-image`](crates/rlx-moss-image/README.md) | MOSS-Image text-to-image, with edit and colour-and-depth LoRAs |
| [`rlx-sdxl`](crates/rlx-sdxl/README.md) | Stable Diffusion XL text-to-image and image-to-image |
| [`rlx-krea2`](crates/rlx-krea2/README.md) | Krea 2 text-to-image, with LoRAs and style references |
| [`rlx-wan`](crates/rlx-wan/README.md) | Wan 2.1 / 2.2 text-to-video and image-to-video |
| [`rlx-uni2`](crates/rlx-uni2/README.md) | UNI2-h pathology ViT-H/14 (packed SwiGLU + registers) |
| [`rlx-hoct`](crates/rlx-hoct/README.md) | HOCT cell tracking (regionprops → edge transformer → ILP) |
| `rlx-bioclip2` | BioCLIP-2 (OpenCLIP ViT-L-14) |
| [`rlx-openclip`](crates/rlx-openclip/README.md) | OpenCLIP ViT-H/14 image encoder with hidden states (IP-Adapter's) |
| [`rlx-clip`](crates/rlx-clip/README.md) | CLIP image + text, zero-shot classification |
| [`rlx-text-encoders`](crates/rlx-text-encoders/README.md) | MPNet, DistilBERT, ModernBERT, GTE (behind `rlx-embed`) |
| [`rlx-timm`](crates/rlx-timm/README.md) | ViT, ResNet and EfficientNetV2 image classifiers |
| [`rlx-chronos`](crates/rlx-chronos/README.md) | Chronos-Bolt and Chronos-2 forecasting |
| [`rlx-kronos`](crates/rlx-kronos/README.md) | Kronos candlestick forecasting |
| [`rlx-gpt2`](crates/rlx-gpt2/README.md) | GPT-2, DistilGPT2, OPT |
| [`rlx-t5`](crates/rlx-t5/README.md) | T5, Flan-T5, mT5, UMT5 |
| [`rlx-speech`](crates/rlx-speech/README.md) | Ten of the speech models below behind one interface, with [browser](crates/rlx-speech-web/README.md) and [iOS / Android](crates/rlx-speech-ffi/README.md) bindings |
| [`rlx-earlybird`](crates/rlx-earlybird/README.md) | Earlybird-29M live English ASR, 17 MB |
| [`rlx-tinyasr`](crates/rlx-tinyasr/README.md) | TinyASR, 75 languages in packs of ~30 MB |
| [`rlx-tiny-voca`](crates/rlx-tiny-voca/README.md) | tiny-voca English TTS, 8 MB |
| [`rlx-paradee`](crates/rlx-paradee/README.md) | Paradee TTS, 4 languages, 8–30 MB |
| [`rlx-phonon`](crates/rlx-phonon/README.md) | Phonon-31M streaming English TTS, 65 MB |
| [`rlx-miskal`](crates/rlx-miskal/README.md) | miskal English and Turkish ASR, 6–8 MB |
| [`rlx-kirinki`](crates/rlx-kirinki/README.md) | Kirinki-110M English dictation, removes fillers, 84 MB |
| [`rlx-chibi-tts`](crates/rlx-chibi-tts/README.md) | chibi-tts Japanese TTS, 10 MB |
| [`rlx-caramel`](crates/rlx-caramel/README.md) | Caramel-2 expressive English TTS, 1.1B |
| [`rlx-zonos3`](crates/rlx-zonos3/README.md) | ZONOS3-Mini TTS, 43 languages |
| [`rlx-bart`](crates/rlx-bart/README.md) | BART, mBART: summarisation, translation, zero-shot text classification |
| [`rlx-depth-anything`](crates/rlx-depth-anything/README.md) | Depth Anything V1 / V2 depth maps |
| [`rlx-segformer`](crates/rlx-segformer/README.md) | SegFormer segmentation |
| [`rlx-ast`](crates/rlx-ast/README.md) | Audio Spectrogram Transformer sound classification |
| [`rlx-clap`](crates/rlx-clap/README.md) | CLAP audio + text, zero-shot sound classification |
| [`rlx-siglip2`](crates/rlx-siglip2/README.md) | SigLIP 2 (fixed-resolution + NaFlex) |
| [`rlx-neuralhash`](crates/rlx-neuralhash/README.md) | NeuralHash perceptual image hashing (vendor network read natively → rlx-ir) |
| `rlx-embed` | embedding runtime |
| `rlx-sam` / `sam2` / `sam3` | SAM family |
| `rlx-sam-ir` | shared mask-decoder IR |
| `rlx-qwen3` | Qwen3 LM |
| `rlx-qwen35` | Qwen3.5 / 3.6 |
| [`rlx-dory`](crates/rlx-dory/README.md) | NVIDIA Nemotron Labs Dory 2.0 / 1.0 looped language models |
| [`rlx-muse-glimmer`](crates/rlx-muse-glimmer/README.md) | Meta Muse Glimmer 1.0 / 1.5 30B: text, pictures and videos |
| [`rlx-muse`](crates/rlx-muse/README.md) | Meta Muse Glimmer and Spark Open 816B-A42B from HF directories (BF16, INT4, NVFP4) or GGUF; audio, disk-paged experts, DFlash drafting; the crate behind `auto_runner`'s `muse` |
| [`rlx-marlin`](crates/rlx-marlin/README.md) | Marlin-4B-Dory (Dory 2.0) with bounded silent reasoning; the crate behind `auto_runner`'s `dory2` |
| [`rlx-lastkv`](crates/rlx-lastkv/README.md) | LastKV language, view-synthesis and video models (library; `auto_runner` with feature `lastkv`) |
| [`rlx-qwen4exp`](crates/rlx-qwen4exp/README.md) | Qwen3.8-Flash-Next, Qwen4-35B-A3B incl. Ora 2.6/3.5bpw (PLE + GDN/QSA + MoE, decode, MTP, native ViT) |
| [`rlx-s1`](crates/rlx-s1/README.md) | S1-mini by Superwhisper ([superwhisper/s1-mini](https://huggingface.co/superwhisper/s1-mini)); ASR transcript text normalization on a Qwen3-0.6B fine-tune — fillers, self-corrections, punctuation, spoken numbers/dates/currency/emails; token-identical to `transformers` greedy |
| [`rlx-fara`](crates/rlx-fara/README.md) | Microsoft Fara1.5 CUA ([Fara1.5-4B](https://huggingface.co/microsoft/Fara1.5-4B) / [9B](https://huggingface.co/microsoft/Fara1.5-9B); Qwen3.5 multimodal) |
| `rlx-llama32` | LLaMA 3.2 |
| `rlx-minicpm5` | MiniCPM5 (Llama-shaped; [openbmb/MiniCPM5-1B](https://huggingface.co/openbmb/MiniCPM5-1B)) |
| [`rlx-nanbeige`](crates/rlx-nanbeige/README.md) | Nanbeige4.2 Looped Transformer ([Nanbeige/Nanbeige4.2-3B](https://huggingface.co/Nanbeige/Nanbeige4.2-3B)) |
| `rlx-tinyllama` | TinyLlama-1.1B (Llama-shaped; [TinyLlama/TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0)) |
| [`rlx-inkling`](crates/rlx-inkling/README.md) | Inkling multimodal MoE ([thinkingmachines/Inkling](https://huggingface.co/thinkingmachines/Inkling)); config + weight map + synth text forward. Inkling 2 Mini ([thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)) text + image prompts from GGUF (+ mmproj) or safetensors; full Q4_K_M ~8–9 tok/s on Metal |
| [`rlx-laguna`](crates/rlx-laguna/README.md) | Laguna MoE ([poolside/Laguna-S-2.1](https://huggingface.co/poolside/Laguna-S-2.1) / XS / [GGUF](https://huggingface.co/unsloth/Laguna-S-2.1-GGUF)); `just fetch-laguna` → `.cache/laguna-s` (nested Unsloth quants; `--prefer Q4_K_M`); packed mmap generate (KV cache, optional Metal/MLX); `--tokenizer-dir` / OpenAI via [`rlx-openai`](crates/rlx-openai/README.md) |
| [`rlx-openai`](crates/rlx-openai/README.md) | Central OpenAI HTTP server (`RegistryBackend`); `--engine qwen3\|laguna\|qwen35\|…` |
| `rlx-gemma` | Gemma / Gemma 2 |
| [`rlx-ling`](crates/rlx-ling/README.md) | Ling 3.0 / BailingMoeV3 ([inclusionAI/Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny)); hybrid KDA + MLA, 128-expert MoE; prefill + decode, parity-checked vs PyTorch reference; `--mxfp4` quantizes the whole model at load time (29.5 → 4.0 GiB, fits a 16 GB CUDA card) |
| [`rlx-motif`](crates/rlx-motif/README.md) | Motif-3 ([Motif-Technologies/Motif-3](https://huggingface.co/Motif-Technologies/Motif-3)); GDLA differential latent attention + MHC hyper-connections (Sinkhorn) + 384-expert PolyNorm MoE; prefill graph, block-level parity vs host references |
| [`rlx-diffusiongemma`](crates/rlx-diffusiongemma/README.md) | DiffusionGemma 26B-A4B ([google/diffusiongemma-26B-A4B-it](https://huggingface.co/google/diffusiongemma-26B-A4B-it)); block-diffusion Gemma 4 MoE encoder/decoder + vision tower, image processor, chat template, entropy-bounded sampler; torch parity on synthetic *and* real weights |
| `rlx-llada2` | LLaDA2 + TIDE offload |
| `rlx-flux2` | FLUX.2 |
| `rlx-vjepa2` | V-JEPA 2 |
| `rlx-yunet` | YuNet face detection (boxes + 5 landmarks) |
| `rlx-wav2vec2-bert` | Wav2Vec2-BERT |
| `rlx-wav2vec2-asr` | Wav2Vec2 CTC forced alignment (WhisperX-style word timestamps) |
| `rlx-whisper` | OpenAI Whisper ASR (segment + word timestamps, optional diarization) |
| [`rlx-moonshine`](crates/rlx-moonshine/README.md) | Useful Sensors Moonshine English ASR (raw 16 kHz PCM enc–dec) |
| [`rlx-cohere-asr`](crates/rlx-cohere-asr/README.md) | Cohere Transcribe 2 (`cohere-transcribe-2.0-nano` 450M, `cohere-transcribe-2.0` 2.1B): 14 languages, language detection, verbatim / clean |
| [`rlx-conformer-ctc`](crates/rlx-conformer-ctc/README.md) | NVIDIA NeMo Conformer-CTC (`stt_en_conformer_ctc_small`, native `.nemo`) |
| `rlx-diarize` | Speaker diarization (embedding + clustering) |
| [`rlx-fft`](crates/rlx-fft/README.md) | Learned butterfly FFT, Welch PSD, fast top-K spectral peaks |
| [`rlx-deepdream`](crates/rlx-deepdream/README.md) | DeepDream on GoogLeNet, DINOv2/v3, SigLIP 2, CLIP and ViT: octaves, jitter, tiled image gradients via `rlx-autodiff`; gradients at parity with torchvision / transformers autograd; Metal demo per model |
| [`rlx-fgd`](crates/rlx-fgd/README.md) | Functional gradient descent with adaptive representations ([arXiv:2606.16926](https://arxiv.org/abs/2606.16926)) — Algorithm 1 + Section 3.1 theory + all four experiments |
| [`rlx-svreg`](crates/rlx-svreg/README.md) | SVReg / Slow SVReg JEPA world models ([content–geometry tradeoff](https://agenticlearning.ai/content-geometry-tradeoff/), Ren et al. 2026) — objectives, training, metrics, CEM planning, the linear experiments |
| [`rlx-vad`](crates/rlx-vad/README.md) | Earshot + Silero VAD (embedded weights, 16 kHz) |
| [`rlx-ten-vad`](crates/rlx-ten-vad/README.md) | TEN-VAD port (embedded weights, 16 kHz, pitch-aware) |
| [`rlx-wake`](crates/rlx-wake/README.md) | Shared wake-word API / mel / WakeCnn / ternary |
| [`rlx-wakeword-core`](crates/rlx-wakeword-core/README.md) | `no_std` mel + WakeCnn + ternary (embedded-ready) |
| [`rlx-wakeword`](crates/rlx-wakeword/README.md) | First-party event-streaming wakeword product |
| [`rlx-wakeword-wasm`](crates/rlx-wakeword-wasm/README.md) | WASM / Web Worker bindings (`wasm-pack`, not crates.io) |
| [`rlx-openwakeword`](crates/rlx-openwakeword/README.md) | Native openWakeWord (ONNX parity optional) |
| [`rlx-nanowakeword`](crates/rlx-nanowakeword/README.md) | Native nanowakeword CNN / lite |
| [`rlx-porcupine`](crates/rlx-porcupine/README.md) | Porcupine-style wake CNN on RLX (no `.ppn`) |
| [`rlx-voxrt`](crates/rlx-voxrt/README.md) | VoxRT-style wake CNN on RLX (no `.vxrt`) |
| `rlx-voxtral` | Mistral Voxtral speech LM |
| `rlx-voxtral-tts` | Voxtral-4B-TTS inference (codec + Ministral LM) |
| `rlx-voxtral-tts-train` | Native RLX voice-clone training (encoder + LoRA) |
| [`rlx-qwen3-tts`](crates/rlx-qwen3-tts/README.md) | Qwen3-TTS — voice clone + CustomVoice TTS, progressive streaming, duplex voice chat (Whisper + Qwen3 LM). [JFK samples + roundtrip audio](crates/rlx-qwen3-tts/examples/audio/) ship in the crate. |
| [`rlx-tts`](crates/rlx-tts/README.md) | RLX FastSpeech2 + WaveRNN TTS (Hub `rlx-tts.rlxp`) |
| `rlx-locateanything` | NVIDIA LocateAnything-3B VLM (grounding) |
| [`rlx-jina-ocr`](crates/rlx-jina-ocr/README.md) | Jina-OCR-v1 (DeepSeek-OCR DeepEncoder + MoE LM + FastMTP) |
| [`rlx-unlimited-ocr`](crates/rlx-unlimited-ocr/README.md) | Baidu Unlimited-OCR VLM (SAM+CLIP DeepEncoder + MoE LM) |
| [`rlx-qwen-svg`](crates/rlx-qwen-svg/README.md) | Qwen-SVG CodeAudio: decode / encode the MDCT `<audio>` track of Qwen-SVG documents (LM not released) |
| [`rlx-unlimited-svg`](crates/rlx-unlimited-svg/README.md) | Baidu Unlimited-SVG: image → editable SVG (same DeepEncoder + MoE LM) |
| [`rlx-ppocrv6`](crates/rlx-ppocrv6/README.md) | PP-OCRv6 tiny/small OCR — native HIR + safetensors (no runtime ONNX) |
| [`rlx-asr`](crates/rlx-asr/README.md) | RLX streaming Conformer ASR (`weights/asr/model.rlxp`); facade `streaming-asr` |
| `rlx-cli` | shared CLI helpers + `rlx-inspect` |
| `rlx-models` | facade (re-exports) + optional `rlx-run` multiplexer |

### How to depend

| Goal | Depend on |
|------|-----------|
| One model only (fast builds) | `rlx-qwen3`, `rlx-sam3`, … |
| Stable `rlx_models::qwen3` paths | `rlx-models` facade |
| CLI / inspect only | `rlx-cli` |

New code that only needs Qwen3 should depend on `rlx-qwen3` directly.

### Per-crate binaries

Each model crate with a CLI has `src/cli.rs` (`pub fn run`) and `src/bin/rlx-<name>.rs`. Shared flag parsing lives in `rlx-cli`.

**`rlx-run`** (in `rlx-models`) is an optional multiplexer over all built-in CLIs. Prefer per-crate binaries when you only need one family — they link less and compile faster.

**SAM unified runner:** `SamRunner` (SAM1/2/3) stays on the facade (`rlx-models/src/sam_runner.rs`) because `rlx-sam2` depends on `rlx-sam`. Per-arch CLIs are on `rlx-sam`, `rlx-sam2`, `rlx-sam3`.

Published `rlx*` crates (`rlx-runtime`, `rlx-flow`, …) are pinned at **0.2.20** in root `[workspace.dependencies]`; every crate uses `{ workspace = true }`. **Local dev** with a sibling `../rlx` checkout: `cp .cargo/config.toml.example .cargo/config.toml` (gitignored patches). **Publish / CI** uses crates.io only — no `.cargo/config.toml`, no `[patch.crates-io]` in committed `Cargo.toml`.

## Running models

### just (shortcuts)

Install [just](https://github.com/casey/just) (`brew install just`). From the repo root:

```sh
just                          # list recipes
just qwen3 -- --weights model.gguf --prompt-ids 1,2,3
just inspect weights/model.gguf
just weights-scan -- --query qwen --json
just qwen3-metal -- --weights model.gguf --device metal --prompt-ids 1,2,3
just fetch-minicpm5
just minicpm5 -- --weights /tmp/rlx-weights/MiniCPM5-1B/model-00000-of-00001.safetensors --device cpu --prompt-ids 1,42 --max-tokens 16
just minicpm5-chat "Hello from MiniCPM5"
just fetch-nanbeige
just nanbeige -- --weights /tmp/rlx-weights/Nanbeige4.2-3B --device cpu --prompt-ids 1,42 --max-tokens 16
just features=all-backends test-nanbeige-backends
just nanbeige-backend-matrix
just features=all-backends bench-nanbeige-backends
```

Pass model CLI flags after `--`. MiniCPM5 details: [crates/rlx-minicpm5/README.md](crates/rlx-minicpm5/README.md) and [MiniCPM5](#minicpm5). GPU backends: `just features=all-backends qwen3 -- --device metal`, `just qwen35-all-backends -- …`, or per-crate `qwen3-all-backends` / `qwen35-all-backends`.

### Per-crate binaries (recommended)

| Binary | Crate | Example |
|--------|-------|---------|
| `rlx-qwen3` | `rlx-qwen3` | `cargo run -p rlx-qwen3 --bin rlx-qwen3 --release -- --weights model.gguf --prompt-ids 1,2,3` |
| `rlx-qwen35` | `rlx-qwen35` | `cargo run -p rlx-qwen35 --bin rlx-qwen35 --release -- …` |
| `rlx-s1` | `rlx-s1` | `cargo run -p rlx-s1 --bin rlx-s1 --release -- --weights ./s1-mini --transcript "so um send the report by uh friday"` ([docs](crates/rlx-s1/README.md)) |
| `rlx-fara` | `rlx-fara` | `just fetch-fara-4b && just fara --model-dir .cache/fara/4b --image shot.png --goal "…" --device cpu` |
| `rlx-llama32` | `rlx-llama32` | `cargo run -p rlx-llama32 --bin rlx-llama32 --release -- …` |
| `rlx-minicpm5` | `rlx-minicpm5` | `cargo run -p rlx-minicpm5 --features tokenizer --release -- --weights …/model.safetensors --prompt-ids 1,42` |
| `rlx-tinyllama` | `rlx-tinyllama` | `cargo run -p rlx-tinyllama --features tokenizer --release -- --weights …/model.safetensors --prompt-ids 1,42` |
| `rlx-gemma` | `rlx-gemma` | `cargo run -p rlx-gemma --bin rlx-gemma --release -- --weights model.gguf --prompt-ids 1,2,3` |
| `rlx-dinov2` | `rlx-dinov2` | `cargo run -p rlx-dinov2 --bin rlx-dinov2 --release -- …` |
| `rlx-dinov3` | `rlx-dinov3` | `cargo run -p rlx-dinov3 --bin rlx-dinov3 --release -- --weights dinov3-vitb16.safetensors --variant vitb16 --image cat.jpg` ([docs](crates/rlx-dinov3/README.md)) |
| `rlx-depth-pro2` | `rlx-depth-pro2` | `just fetch-depth-pro2 S && just depth-pro2 -- --weights weights/depth/depthpro2-s --fov weights/depth/depthpro2-focal --image photo.jpg --out depth.png` ([docs](crates/rlx-depth-pro2/README.md)) |
| `rlx-loopmap` | `rlx-loopmap` | `just fetch-loopmap && just loopmap -- --weights weights/3d/loopmap --image a.jpg --image b.jpg --out recon/` ([docs](crates/rlx-loopmap/README.md)) |
| `rlx-uni2` | `rlx-uni2` | `cargo run -p rlx-uni2 --bin rlx-uni2 --release -- --weights uni2h.safetensors --image tile.png` ([docs](crates/rlx-uni2/README.md)) |
| `rlx-hoct` | `rlx-hoct` | `just fetch-hoct && just hoct -- track -m .cache/hoct/general_v0.safetensors --labels labels.raw -o /tmp/out` ([docs](crates/rlx-hoct/README.md)) |
| `rlx-bioclip2` | `rlx-bioclip2` | `cargo run -p rlx-bioclip2 --bin rlx-bioclip2 --release -- --model-dir weights/bioclip-2 --image photo.jpg --labels "cat,dog"` |
| `rlx-openclip` | `rlx-openclip` | `cargo run -p rlx-openclip --release -- --weights weights/ip-adapter/models/image_encoder --image a.jpg --image b.jpg` ([docs](crates/rlx-openclip/README.md)) |
| `rlx-clip` | `rlx-clip` | `cargo run -p rlx-clip --release -- --model-dir weights/clip-b32 --image a.png --labels "a cat,a dog"` ([docs](crates/rlx-clip/README.md)) |
| `rlx-timm` | `rlx-timm` | `cargo run -p rlx-timm --release -- --model-dir weights/vit --image a.jpg --top-k 5` ([docs](crates/rlx-timm/README.md)) |
| `rlx-chronos` | `rlx-chronos` | `cargo run -p rlx-chronos --release -- --model-dir weights/chronos-2 --series history.csv --horizon 28` ([docs](crates/rlx-chronos/README.md)) |
| `rlx-gpt2` | `rlx-gpt2` | `cargo run -p rlx-gpt2 --release -- --weights weights/gpt2 --prompt "Hello"` ([docs](crates/rlx-gpt2/README.md)) |
| `rlx-t5` | `rlx-t5` | `cargo run -p rlx-t5 --release -- --model-dir weights/flan-t5-small --text "translate English to German: Hello"` ([docs](crates/rlx-t5/README.md)) |
| `rlx-earlybird` | `rlx-earlybird` | `cargo run -p rlx-earlybird --release -- --weights earlybird/ --wav audio16k.wav --stream` ([docs](crates/rlx-earlybird/README.md)) |
| `rlx-tinyasr` | `rlx-tinyasr` | `cargo run -p rlx-tinyasr --release -- --model tinyasr/ --lang en audio16k.wav` ([docs](crates/rlx-tinyasr/README.md)) |
| `rlx-tiny-voca` | `rlx-tiny-voca` | `cargo run -p rlx-tiny-voca --release -- --model tiny-voca/ --text "Hello there." --out hello.wav` ([docs](crates/rlx-tiny-voca/README.md)) |
| `rlx-paradee` | `rlx-paradee` | `cargo run -p rlx-paradee --release -- --model paradee/ --text "Hello there." --out hello.wav` ([docs](crates/rlx-paradee/README.md)) |
| `rlx-phonon` | `rlx-phonon` | `cargo run -p rlx-phonon --release -- --model phonon-31m-en --text "Hello there." --out hello.wav` ([docs](crates/rlx-phonon/README.md)) |
| `rlx-miskal` | `rlx-miskal` | `cargo run -p rlx-miskal --release -- --model miskal-en/ audio16k.wav` ([docs](crates/rlx-miskal/README.md)) |
| `rlx-kirinki` | `rlx-kirinki` | `cargo run -p rlx-kirinki --release -- --model kirinki/ audio16k.wav` ([docs](crates/rlx-kirinki/README.md)) |
| `rlx-chibi-tts` | `rlx-chibi-tts` | `cargo run -p rlx-chibi-tts --release -- --model chibi/ --text "こんにちは。" --out hello.wav` ([docs](crates/rlx-chibi-tts/README.md)) |
| `rlx-caramel` | `rlx-caramel` | `cargo run -p rlx-caramel --release -- --model caramel-2/ --text "Hello there." --out hello.wav` ([docs](crates/rlx-caramel/README.md)) |
| `rlx-zonos3` | `rlx-zonos3` | `cargo run -p rlx-zonos3 --release -- --model zonos3/ --text "Hello there." --out hello.wav` ([docs](crates/rlx-zonos3/README.md)) |
| `rlx-z-image` | `rlx-z-image` | `cargo run -p rlx-z-image --release -- --model-dir Z-Image-Turbo --bf16 --prompt "a red fox in the snow" --output fox.png` ([docs](crates/rlx-z-image/README.md)) |
| `rlx-qwen-image` | `rlx-qwen-image` | `cargo run -p rlx-qwen-image --release -- --model-dir Qwen-Image-2.1-Turbo --prompt "a red fox in the snow" --output fox.png` ([docs](crates/rlx-qwen-image/README.md)) |
| `rlx-sdxl` | `rlx-sdxl` | `cargo run -p rlx-sdxl --release -- --model stable-diffusion-xl-base-1.0 --prompt "a red fox in the snow" --output fox.png` ([docs](crates/rlx-sdxl/README.md)) |
| `rlx-krea2` | `rlx-krea2` | `cargo run -p rlx-krea2 --release -- --model-dir Krea-2-Turbo --prompt "a red fox in the snow" --output fox.png` ([docs](crates/rlx-krea2/README.md)) |
| `rlx-moss-image` | `rlx-moss-image` | `cargo run -p rlx-moss-image --release -- --model-dir MOSS-Image-SFT --prompt "a red fox in the snow" --output fox.png` ([docs](crates/rlx-moss-image/README.md)) |
| `rlx-dory` | `rlx-dory` | `cargo run -p rlx-dory --release -- --model Dory2.0-4B-Q4_K_M.gguf --prompt "What is the capital of France?" --loops 2` ([docs](crates/rlx-dory/README.md)) |
| `rlx-kronos` | `rlx-kronos` | `cargo run -p rlx-kronos --release -- --model-dir Kronos-small --tokenizer-dir Kronos-Tokenizer-base --csv history.csv --horizon 24 --out forecast.csv` ([docs](crates/rlx-kronos/README.md)) |
| `rlx-muse-glimmer` | `rlx-muse-glimmer` | `cargo run -p rlx-muse-glimmer --release -- --model Muse-Glimmer-1.5-30B-Q4_K.gguf --mmproj mmproj.gguf --image cat.jpg --prompt "What is this?"` ([docs](crates/rlx-muse-glimmer/README.md)) |
| `rlx-muse` | `rlx-muse` | `cargo run -p rlx-muse --release -- --weights weights/lm/muse-glimmer-1.5-gguf --prompt "What is this?" --image cat.png` ([docs](crates/rlx-muse/README.md)) |
| `rlx-wan` | `rlx-wan` | `cargo run -p rlx-wan --release -- --model-dir Wan2.1-T2V-1.3B-Diffusers --prompt "a red fox in the snow" -o fox.avi` ([docs](crates/rlx-wan/README.md)) |
| `rlx-bart` | `rlx-bart` | `cargo run -p rlx-bart --release -- --model-dir weights/distilbart-cnn-6-6 --file article.txt` ([docs](crates/rlx-bart/README.md)) |
| `rlx-depth-anything` | `rlx-depth-anything` | `cargo run -p rlx-depth-anything --release -- --model-dir weights/da2 --image a.jpg --out depth.png` ([docs](crates/rlx-depth-anything/README.md)) |
| `rlx-segformer` | `rlx-segformer` | `cargo run -p rlx-segformer --release -- --model-dir weights/ade --image street.jpg --out-dir out` ([docs](crates/rlx-segformer/README.md)) |
| `rlx-ast` | `rlx-ast` | `cargo run -p rlx-ast --release -- --model-dir weights/ast --audio dog.wav` ([docs](crates/rlx-ast/README.md)) |
| `rlx-clap` | `rlx-clap` | `cargo run -p rlx-clap --release -- --model-dir weights/clap --audio dog.wav --labels "a dog,rain"` ([docs](crates/rlx-clap/README.md)) |
| `rlx-siglip2` | `rlx-siglip2` | `cargo run -p rlx-siglip2 --bin rlx-siglip2 --release -- --model-dir weights/siglip2-base-224 --image photo.jpg --labels "cat,dog"` |
| `rlx-neuralhash` | `rlx-neuralhash` | `R=/System/Library/Frameworks/Vision.framework/Versions/A/Resources; cargo run -p rlx-neuralhash --bin rlx-neuralhash --release --  --seed $R/neuralhash_128x96_seed1.dat --image photo.jpg` ([docs](crates/rlx-neuralhash/README.md)) |
| `rlx-vjepa2` | `rlx-vjepa2` | `cargo run -p rlx-vjepa2 --bin rlx-vjepa2 --release -- …` |
| `rlx-wav2vec2-bert` | `rlx-wav2vec2-bert` | `cargo run -p rlx-wav2vec2-bert --bin rlx-wav2vec2-bert --release -- …` |
| `rlx-whisper` | `rlx-whisper` | `cargo run -p rlx-whisper --bin rlx-whisper --release -- --weights model.safetensors --wav audio16k.wav` |
| `rlx-moonshine` | `rlx-moonshine` | `cargo run -p rlx-moonshine --bin rlx-moonshine --release -- --weights moonshine-tiny/ --wav audio16k.wav` |
| `rlx-cohere-asr` | `rlx-cohere-asr` | `cargo run -p rlx-cohere-asr --release -- --weights weights/asr/cohere-transcribe-2.0-nano --wav audio16k.wav [--language en]` ([docs](crates/rlx-cohere-asr/README.md)) |
| `rlx-fft` | `rlx-fft` | `cargo run -p rlx-fft --release -- bench-welch-peaks --n-fft 256 --batch 32 --strategy auto` ([docs](crates/rlx-fft/README.md)) |
| `rlx-vad` | `rlx-vad` | `cargo run -p rlx-vad --release -- --backend silero --wav audio16k.wav` ([docs](crates/rlx-vad/README.md)) |
| `rlx-ten-vad` | `rlx-ten-vad` | `cargo run -p rlx-ten-vad --release -- --wav audio16k.wav` ([docs](crates/rlx-ten-vad/README.md)) |
| `rlx-translate` | `rlx-translate` | `cargo run -p rlx-translate --release -- translate en_US-fr_FR "the sea is warm"` ([docs](crates/rlx-translate/README.md)) |
| `rlx-wakeword` | `rlx-wakeword` | `just wakeword-demo -- --wav clip.wav --hop-ms 40` |
| `rlx-openwakeword` | `rlx-openwakeword` | `just openwakeword-demo -- --wav clip.wav` |
| `rlx-nanowakeword` | `rlx-nanowakeword` | `just nanowakeword-demo -- --wav clip.wav` |
| `rlx-porcupine` | `rlx-porcupine` | `just porcupine-demo -- --wav clip.wav` |
| `rlx-voxrt` | `rlx-voxrt` | `just voxrt-demo -- --wav clip.wav` |
| `rlx-voxtral` | `rlx-voxtral` | `cargo run -p rlx-voxtral --bin rlx-voxtral --release -- --weights model_dir --wav audio16k.wav --transcribe` |
| `rlx-voxtral-tts` | `rlx-voxtral-tts` | `just voxtral-tts -- --model-dir DIR --text "Hello" --voice neutral_female -o out.wav` |
| `rlx-voxtral-tts-train` | `rlx-voxtral-tts-train` | `just voxtral-tts-train-production -- --model-dir DIR --wav-dir WAVS --device auto` |
| `rlx-locateanything` | `rlx-locateanything` | `cargo run -p rlx-locateanything --bin rlx-locateanything --release -- --model-dir DIR --dry` |
| `rlx-sam1` | `rlx-sam` | `cargo run -p rlx-sam --bin rlx-sam1 --release -- …` |
| `rlx-sam2` | `rlx-sam2` | `cargo run -p rlx-sam2 --bin rlx-sam2 --release -- …` |
| `rlx-sam3` | `rlx-sam3` | `cargo run -p rlx-sam3 --bin rlx-sam3 --release -- …` |
| `rlx-flux2` | `rlx-flux2` | `cargo run -p rlx-flux2 --bin rlx-flux2 --release -- …` |
| `rlx-flux2-serve` | `rlx-flux2` | JSON-lines server on stdin |
| `rlx-inspect` | `rlx-cli` | `cargo run -p rlx-cli --bin rlx-inspect -- model.gguf` |

Flags match the corresponding `rlx-run` subcommand (without the subcommand name).

### Multiplexer (`rlx-run`)

```sh
cargo run -p rlx-models --bin rlx-run --release --features metal -- \
    qwen3 --weights Qwen3-0.6B-Q4_K_M.gguf --device metal --prompt-ids 1,17,42

cargo run -p rlx-models --bin rlx-run -- inspect Qwen3-0.6B-Q4_K_M.gguf
```

`rlx-inspect` dumps format, tensor count, dtype histogram, GGUF metadata, MTP heads, and multi-`.gguf` dir hints (`--prefer Q4_K_M`).

**Local discovery:** `rlx-inspect scan` walks LM Studio, Ollama, Hugging Face hub (MLX/vLLM), Lemonade, and RLX local dirs on macOS/Linux/Windows (`weights/`, `.cache/`, `%TEMP%/rlx-weights` or `/tmp/rlx-weights`, `$RLX_WEIGHTS_DIR`, `$RLX_WEIGHTS_PATHS`). `rlx-inspect resolve <query>` picks one path (prefers `Q4_K_M`). Library: `rlx_core::weights_discover` / `rlx_models::{scan_weights, resolve_weight_query, …}` (see [crates/rlx-models-core/README.md](crates/rlx-models-core/README.md)). Short `--weights` names that are not existing paths also resolve via the same scanner when CLIs use `resolve_weights_cli`.

### Custom CLI

Downstream tools can register runners without forking `rlx-models`:

```rust
use rlx_cli::{dispatch, register_cli};

register_cli("my-model", "…", |args| { /* … */ });
dispatch(&argv)?;
```

See `crates/rlx-models/examples/register_custom_runner.rs`.

### Examples (facade)

Integration templates on the `rlx-models` package:

```sh
cargo run -p rlx-models --example run_qwen3_gguf --release -- [args]
just example-qwen3-gguf -- /path/to/model.gguf
```

| File | What it does |
|---|---|
| `run_qwen3_safetensors.rs` | Qwen3 from HF safetensors, builder API, streaming greedy decode |
| `run_qwen3_gguf.rs` | Same from `.gguf` (Q4_K_M / Q5_K_M / Q6_K), MTP head detection |
| `run_sam1.rs` | SAM 1 — encode image, prompt encoder + mask decoder |
| `run_sam2.rs` | SAM 2 — FPN + memory attention |
| `run_sam3.rs` | SAM 3 — text-conditioned detection + masks |
| `qwen3_gguf_inference.rs` | Detailed Qwen3 GGUF walk-through |
| `gguf_qwen3_probe.rs` | Validate `hf_to_gguf_name` against a real GGUF |
| `qwen3_matrix.rs` | (B, L, mode) × (CPU, Metal, MLX, wgpu) parity + perf across backends |
| `minicpm5_download.rs` | Fetch [openbmb/MiniCPM5-1B](https://huggingface.co/openbmb/MiniCPM5-1B) safetensors (`hf-download`) |
| `minicpm5_gguf_download.rs` | Fetch GGUF quants (Q4_K_M / Q8_0 / F16) |
| `run_minicpm5.rs` | `MiniCpm5Runner` prefill + greedy decode from safetensors |
| `minicpm5_forward_bench.rs` | Wall-clock prefill/decode across backends (real 1B weights) |
| `minicpm5_chat.py` | HF chat template → `rlx-minicpm5` (`just minicpm5-chat`) |

#### Qwen3-TTS samples

Audio and charts live in [`crates/rlx-qwen3-tts`](crates/rlx-qwen3-tts/README.md). **Duplex voice chat** (bundled question → JFK-clone reply):

<video controls preload="metadata" src="crates/rlx-qwen3-tts/examples/audio/voice_chat_question.mp4"></video>

<video controls preload="metadata" src="crates/rlx-qwen3-tts/examples/audio/voice_chat_reply.mp4"></video>

![Voice-chat roundtrip latency](crates/rlx-qwen3-tts/examples/charts/voice_chat_latency.svg)

Three **JFK voice-clone** clips (`ask_not`, `moon`, `rlx_intro`) — ECAPA cosine 0.95+, WER 0–3.8 %. Full metrics, streaming API, and `just voice-chat-demo`: [crate README](crates/rlx-qwen3-tts/README.md).

SAM examples synthesize a 1024×1024 RGB gradient — swap in `image::open(path)` for real images.

```sh
just fetch-minicpm5
just example run_minicpm5 --release
```

### Weight fetch (optional)

`docker/qwen3-fetch/` — container pulls HF checkpoints into `./weights`; host runs `cargo test` / benches natively.

```sh
just fetch-qwen3
# Qwen3.5-0.8B Base safetensors + unsloth GGUF (Q4_K_M default)
just fetch-qwen35-08b
# or pick a specific GGUF quant:
just fetch-qwen35-gguf Q3_K_S
# or: docker build -t rlx-qwen3-fetch docker/qwen3-fetch && …
just fetch-minicpm5
just fetch-minicpm5-gguf Q4_K_M
```

## What's here

- **`qwen3`** — Qwen3 decoder LM (GQA, QK-norm, RoPE, SwiGLU, tied embeddings). Safetensors + GGUF; optional `qwen3.rlx.toml`. See [Qwen3](#qwen3).
- **`qwen35`** — Qwen3.5 / 3.6 hybrid (gated DeltaNet + periodic attention + optional MTP). GGUF via `Qwen35Runner`; optional `qwen35.rlx.toml`. Parity: `examples/qwen35_compare.rs` with the llama.cpp reference script in `examples/`.
- **`gemma`** — Gemma / Gemma 2 / 3 / 4 (GQA, RoPE, GeGLU, tied weights, Gemma2 softcap). Safetensors + GGUF; optional `gemma.rlx.toml`. See [crates/rlx-gemma/README.md](crates/rlx-gemma/README.md). CLI: `rlx-gemma` / `rlx-run gemma`. Tests: `cargo test -p rlx-gemma --release -- gemma2` (synthetic Gemma 2), parity vs PyTorch `RLX_GEMMA_WEIGHTS=… RLX_GEMMA_CONFIG=… just test-gemma-parity`; backends: `just features=all-backends test-gemma-backends`. Also runs [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2) text + audio embeddings and the [null-space audio head](https://bruno-hays.github.io/posts/maeb-null-space-audio/), both at HF parity on CPU, Metal and MLX (`just test-embeddinggemma2-parity`); see [crates/rlx-gemma/README.md](crates/rlx-gemma/README.md#embeddinggemma-2-text--audio-and-the-null-space-audio-head).
- **`bert`** — BERT graph builder (MiniLM, BGE, all-MiniLM-L6-v2).
- **`nomic`** — NomicBERT (RoPE + SwiGLU).
- **`vision`** — NomicVision-style encoders.
- **`dinov2`** — DINOv2 ViT (B/14, L/14, g/14).
- **`dinov3`** — [DINOv3](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m) ViT (2-D axial RoPE, separate q/k/v/o, LayerScale, register tokens, optional gated GeGLU MLP). CLI: `rlx-dinov3`. Bit-exact vs HF on CPU/Metal/MLX/wgpu. Gated weights. See [crates/rlx-dinov3/README.md](crates/rlx-dinov3/README.md).
- **`depth-pro2`** — [Apple Depth Pro 2](https://huggingface.co/apple/DepthPro2) metric monocular depth: a timm DINOv3 trunk whose later blocks attend across a clip's frames, a DPT decoder, and the shared focal-length estimator. Photos, clips and video (buffered overlapping clips, or unbuffered frame by frame against a device-resident key–value cache). At parity with Apple's PyTorch code on all four sizes (S/B/L/H) on CPU/Metal/MLX/wgpu. CLI: `rlx-depth-pro2`. Research-only weights. See [crates/rlx-depth-pro2/README.md](crates/rlx-depth-pro2/README.md).
- **`loopmap`** — [Meta LoopMap](https://github.com/facebookresearch/loopmap) structure-from-motion: VGGT-Ω looped as a latent optimizer (images encoded once, the frame / global aggregator re-run on a fused latent state until it settles), poses + depth + points, incremental and merged reconstruction, and random-depth detached post-training with the paper's loss. Per-pass parity with the released PyTorch code on CPU/Metal/MLX/wgpu on a random model built from the released modules; the gated checkpoint has not been run here. CLI: `rlx-loopmap` (`run`, `train`, `make-samples`, `study`). FAIR noncommercial weights. See [crates/rlx-loopmap/README.md](crates/rlx-loopmap/README.md).
- **`minimax-h3`** — [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) (Hailuo 3.0) omni-modal video+audio generation: one 33B flow-matching DiT attends over a single packed sequence of text, conditioning media, audio and video rows (no cross-attention). All four tasks (`t2va`/`i2va`/`fl2va`/`ref2va`); CLI: `rlx-minimax-h3 inspect|plan`. See [crates/rlx-minimax-h3/README.md](crates/rlx-minimax-h3/README.md).
- **`trellis2`** — [TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B) image→3D (structure/shape/texture flow DiTs + sparse VAEs + dual-grid mesh). Host DiT/VAE path + `Trellis2Runner`; CLI: `rlx-trellis2` / `just trellis2`. See [crates/rlx-trellis2/README.md](crates/rlx-trellis2/README.md).
- **`uni2`** — [MahmoodLab/UNI2-h](https://huggingface.co/MahmoodLab/UNI2-h) pathology ViT-H/14 (packed SwiGLU MLP, 8 register tokens, `no_embed_class`). CLI: `rlx-uni2`. Gated CC-BY-NC-ND weights. See [crates/rlx-uni2/README.md](crates/rlx-uni2/README.md).
- **`hoct`** — Higher-Order Cell Tracking Transformer ([arXiv:2607.11754](https://arxiv.org/abs/2607.11754)): regionprops → kNN graph → edge transformer → HiGHS ILP → CTC/GEFF. CLI: `rlx-hoct`. See [crates/rlx-hoct/README.md](crates/rlx-hoct/README.md).
- **`bioclip2`** — BioCLIP-2, an OpenCLIP ViT-L-14 (image + text towers → shared 768-d embeddings, zero-shot). Pure-Rust PIL preprocessing; 100% parity vs `open_clip` on CPU/Metal/MLX/wgpu. CLI: `rlx-bioclip2`. See [crates/rlx-bioclip2/README.md](crates/rlx-bioclip2/README.md).
- **`openclip`** — OpenCLIP ViT-H/14 (LAION-2B) image encoder in the `CLIPVisionModelWithProjection` layout, as shipped by [IP-Adapter](https://huggingface.co/h94/IP-Adapter): 1024-d embedding and the hidden states of any layers. Bit-exact PIL preprocessing; `transformers` parity on the real weights, CPU only so far. CLI: `rlx-openclip`. See [crates/rlx-openclip/README.md](crates/rlx-openclip/README.md).
- **`siglip2`** — [SigLIP 2](https://huggingface.co/blog/siglip2) sigmoid-loss image + text encoder (attention-pooling MAP head, `gelu_pytorch_tanh`, multilingual Gemma tokenizer, sigmoid zero-shot). Both the **fixed-resolution** (`siglip2-base-patch16-224`, …) and **NaFlex** (variable resolution/aspect ratio) families. Pure-Rust preprocessing; HuggingFace parity (cos = 1.0) on CPU/Metal/MLX/wgpu/CUDA. CLI: `rlx-siglip2`. See [crates/rlx-siglip2/README.md](crates/rlx-siglip2/README.md).
- **`neuralhash`** — [NeuralHash](https://github.com/AsuharietYgvar/AppleNeuralHash2ONNX) perceptual image hashing: 225-layer MobileNetV3 (instance-norm + hard-swish + squeeze-excite) → 128 floats, then a `[96, 128]` seed projection → 96-bit hash. The architecture is read natively from the  container that installs the framework (LZFSE `pbze` decoded inline) and built as an rlx-ir graph — ONNX is a validation-only path behind the `onnx-parity` feature. **Bit-identical hashes vs. an independent PyTorch reference on the shipping macOS model**, and across all 7 backends. Model files are never redistributed. PIL-exact bicubic preprocessing (99.98% bit-exact vs Pillow). CLI: `rlx-neuralhash`. See [crates/rlx-neuralhash/README.md](crates/rlx-neuralhash/README.md).
- **`sam`**, **`sam2`**, **`sam3`** — Segment Anything encoders + mask decoders. Optional `sam.rlx.toml` next to weights (reference: `crates/rlx-sam/src/sam.rlx.toml`).
- **`yunet`** — [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) face detection: boxes + 5 landmarks from a lightweight 2D-BN depthwise CNN. Parity vs the official ONNX export; CPU + Metal. Library: `rlx_yunet::YuNet::load`.
- **`flux2`** — FLUX.2 rectified-flow denoiser. `rlx-flux2` CLI; presets `flux2_dev()`, `flux2_klein_4b()`, `flux2_klein_9b()`. VAE, CFG, img2img, LoRA, `hf-download`, `rlx-flux2-serve`. GPU backends via `rlx-models` features (`metal`, `cuda`, …).
- **`embed`** — `RlxEmbed`, registry, tokenizers, pooling. `from_pretrained` with `hf-download`.
- **`config`**, **`weight_loader`** — HF config parsing; `WeightMap` + `GgufLoader` (K-quants, MTP isolation).
- **`sentencepiece`** — `rlx_core::sentencepiece`: SentencePiece in Rust, with no C++ or protobuf. It reads `.model` files and Unigram `tokenizer.json` (unigram, BPE, word, char), and provides charsmap normalization with offsets, byte fallback, spans, `bos`/`eos`/`reverse`/`unk`, n-best and sampling. It matched the C++ library on 9215 of 9215 checks over 20 models (`just test-sentencepiece-parity MODEL…`). Pocket TTS, Kyutai TTS and Moshi tokenize with it. See [crates/rlx-models-core/README.md](crates/rlx-models-core/README.md#sentencepiece-sentencepiece).
- **`fft`** — Learned butterfly FFT, mel/Welch pipelines, IO-aware Welch peak picker (`AutoWelchPeaks`), fused `Op::WelchPeaks` on GPU. CLI: `rlx-fft`. See [crates/rlx-fft/README.md](crates/rlx-fft/README.md).
- **`mamba`** — Mamba1 SSM block (`rlx-mamba`); SSM via `rlx-ssm` + `SelectiveScan`. See [crates/rlx-mamba/README.md](crates/rlx-mamba/README.md).
- **`lfm`** — [LiquidAI LFM2 / LFM2.5](https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF) hybrid **ShortConv + GQA-attention** decoder. GGUF (`arch=lfm2`) via `Lfm2GgufRunner` (per-layer attn/conv routing from `attention.head_count_kv`, depthwise causal conv, SwiGLU, tied head); CLI `rlx-lfm` / example `lfm2_generate`. Text via the GGUF gpt2 BPE (`--features tokenizer`); weights stay packed (`DequantMatMul`). **Incremental O(n) decode** (per-layer conv-state + KV cache; token-identical to the O(n²) re-prefill reference) with a **cached compiled graph** (warm `generate` calls skip build + weight re-attach — ~3× faster). Build `--release`: ~5 tok/s CPU, ~7.5 tok/s Metal on LFM2.5-2.6B-Q4_K_M (F32 dequant cache is the fast path — do **not** set `RLX_DEQUANT_CACHE=0`, ~8× slower). **CPU decode defaults to the wide-matmul int8 fast path** (~2× TPS — LFM2.5-1.2B-Q4_K_M ~19 → ~29 tok/s; routes the LM head + large FFN GEMVs to a parallel int8 kernel, small matmuls stay on AMX/Accelerate). It quantizes the activation to Q8 (not bit-identical to the F32 path, can flip rare near-tie greedy tokens); override the crossover with `RLX_Q4K_FUSED_MIN_N=<n>` (set huge to disable). GPU decode keeps a **device-resident KV cache** (Metal/MLX/CUDA/ROCm; `bind_gpu_handle` + logits-only readback — no per-step KV host round-trip) and computes the tied lm_head as `embed @ hiddenᵀ` (transposes the tiny activation, not the ~512 MB embedding, each step) — bit-identical and a general win (LFM2.5-1.2B-Q4_K_M: **Metal ~65 → ~97 tok/s**). Combined with **stride-based rank-3 seq-major attention on CUDA** (no per-step KV transpose; `RLX_CUDA_ATTN_RANK4=1` reverts) this **~2×'d CUDA decode** (~17 → ~35 tok/s, → ~39 with `RLX_CUDA_Q4K_GEMV_COOP=1`). Token-identical across CPU/Metal/MLX/CUDA. Coherent on CPU/Metal/MLX/wgpu/Vulkan ("The capital of France is" ⇒ " Paris."); wgpu and Vulkan run the graph natively, and `Device::OpenGl` (the WebGL2 planner, attention legalized into matmul + softmax) matches HF on LFM2.5-230M to 5.6e-5. Legacy SSM decode path also present.
- **`lfm3-audio`** — [LiquidAI LFM3-Audio-2B](https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF) (LM GGUF `arch=lfm3` + mmproj `lfm3a`/`lfm3a_gen`): ASR, TTS and interleaved spoken chat. LFM3 hybrid LM (width-7 short conv, full + 256-step sliding GQA with per-head sigmoid gates, sandwich norms, half-rotary RoPE), LFM2 speech encoder, 3-layer bidirectional depth decoder sampling 12 codebooks per frame over 3 MaskGIT passes, and the Liquid codec (FSQ → LFM3 → iSTFT, 24 kHz) — all four stacks from one trunk builder. Every stage matches a torch port of the released code on CPU (arm64, x86), Metal, MLX, ROCm, CUDA, Vulkan and wgpu (`all-backends`; CUDA, Vulkan, wgpu on Q8_0); Metal Q4_K_M decodes ~60 tok/s and writes speech ~2× faster than real time after warm-up. CLI `rlx-lfm3-audio asr|tts|chat` — [crates/rlx-lfm3-audio/README.md](crates/rlx-lfm3-audio/README.md).
- **`cohere-asr`** — [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (`cohere_asr_v2`, nano 450M and full 2.1B): FastConformer encoder with RoPE, QK-RMSNorm and SwiGLU, GQA Transformer decoder, 14 languages with detection, verbatim or clean transcripts, plus the word timestamp (CTC) and word boundary heads' logits. Greedy tokens identical to transformers on CPU, Metal and MLX; each checkpoint's 56 published sample transcripts match NeMo's. On Apple GPUs the encoder runs on MLX and the decoder on Metal: 67× (nano) and 27× (2.0) real time on a 25.7 s clip, against 55–61× and 27–28× for transformers on MPS; the checkpoint is memory-mapped and bf16 weights streamed into the graphs (`--encoder-device metal`: 1.7 / 5.1 GB peak). CLI `rlx-cohere-asr` — [crates/rlx-cohere-asr/README.md](crates/rlx-cohere-asr/README.md).
- **`liquid-codec`** — [LiquidAI LiquidCodec](https://huggingface.co/LiquidAI/Liquid-Codec): 24 kHz speech ↔ 12 grouped-FSQ tokens per 80 ms frame (12.5 Hz, ≈1.65 kbps). STFT front end, 8-layer causal LFM3 encoder and 8-layer sliding-window LFM3 decoder from the `rlx-lfm3-audio` trunk builder. Streaming encode (frames out 20 ms after they end) and decode, both KV-cached step graphs giving the same codes and audio as whole-clip calls, 1.5–5 ms per 80 ms frame on CPU/Metal/CUDA; long clips encode in chunks (10 min < 1 GB). Codes identical to and audio within 8e-6 of LiquidAI's own modeling code on CPU (arm64, x86), Metal, MLX, wgpu, Vulkan, CUDA (TF32 off), ROCm and CoreML. Also reads the `audio_tokenizer/` of LFM3-Audio checkpoints. CLI `rlx-liquid-codec encode|decode|roundtrip [--stream]` — [crates/rlx-liquid-codec/README.md](crates/rlx-liquid-codec/README.md).
- **`minimax`**, **`nemotron`** — hybrid runners using `rlx-ssm` decode-step stages.
- **`minicpm5`** — MiniCPM5 edge LMs (Llama-shaped 1B). Wraps `Llama32Runner`; safetensors + GGUF. See [MiniCPM5](#minicpm5) and [crates/rlx-minicpm5/README.md](crates/rlx-minicpm5/README.md).
- **`tinyllama`** — TinyLlama-1.1B (Llama-shaped; 2048 hidden, 22 layers). Wraps `Llama32Runner`; safetensors + GGUF. See [TinyLlama](#tinyllama) and [crates/rlx-tinyllama/README.md](crates/rlx-tinyllama/README.md).
- **`carbon`** — [Carbon](https://huggingface.co/HuggingFaceBio/Carbon-500M) decoder-only **DNA** LMs (500M / 3B / 8B; Llama-shaped, tied embeddings). Wraps `Llama32Runner` and adds a native `HybridDNATokenizer` (Qwen3 byte-level BPE for text + algorithmic 6-mer coding for `<dna>…</dna>` regions, ≈6 bp/token). CLI: `rlx-carbon`. See [crates/rlx-carbon/README.md](crates/rlx-carbon/README.md).
- **`qwen3-tts`** — Qwen3-TTS Base (voice clone) + CustomVoice. ECAPA x-vector, 28-layer talker, 16-group code predictor, 12 Hz Mimi decode. [`VoiceClone`](crates/rlx-qwen3-tts/README.md#library-api) API, progressive streaming, and `bidirectional_voice_chat` (Whisper → Qwen3-0.6B → TTS). See [Qwen3-TTS](#qwen3-tts).
- **`voxtral-tts`** — Voxtral-4B-TTS native inference (Tekken tokenizer, codec decode, compiled LM). **`voxtral-tts-train`** — RLX autodiff training for reference-audio cloning (codec encoder + full attention LoRA). See [Voxtral TTS](#voxtral-tts).
- **`jlens`** — **Jacobian lens**: read out what an internal activation is disposed to make a model *say*, via `lens_l(h) = unembed(J_l · h)` with `J_l = E[∂h_final/∂h_l]`. A native port of the reference for *Verbalizable Representations Form a Global Workspace in Language Models*, **validated against it to 1.3–2.8e-6**. Model-agnostic behind one `LensModel` trait — four implementations (Qwen3.5 hybrid GGUF, Qwen3 dense safetensors, DINOv3, Qwen2.5-VL). Fits on CPU/Metal/MLX/CUDA/ROCm (agreeing to ~1e-7); *applying* a fitted lens is a forward pass, so any backend can do it. `examples/vl_report.rs` is one command for the whole vision-language picture — per-layer attention, per-word image masks, patch segmentation, transported word readout. See [Interpretability](#interpretability--the-jacobian-lens) and [crates/rlx-jlens/README.md](crates/rlx-jlens/README.md).
- **`fgd`** — **Functional gradient descent with adaptive representations** ([arXiv:2606.16926](https://arxiv.org/abs/2606.16926), NeurIPS 2026): gradient descent in *function space* rather than on a fixed parametrisation. A fixed approximation of the (infinite-dimensional) functional gradient leaves an error floor the iteration never gets below; the paper refines the representation mid-optimisation using a test built only from computable quantities, and folds that approximation into the convergence proof. Algorithm 1, the Section 3.1 theory in closed form, and **all four experiments** — `L²` fitting, RKHS regression over decision trees in `L^∞`, the wave equation in Sobolev/frequency space, and radiance fields (a DDA volumetric renderer with exact per-voxel integration, NeRF cameras, spherical-harmonic colour). `Refinement::Fixed` turns the same driver into the paper's fixed-representation baseline, so both sides of the comparison run on one code path. Verified rather than assumed: the descent lemma and the Polyak-Łojasiewicz rate against real runs, the `L^∞` Lipschitz bound against the actual sup-norm error, and **Proposition A.3's radiance gradient against finite differences of the loss** (agreeing to 0.4%). Seven defects in the authors' reference code are documented in [crates/rlx-fgd/README.md](crates/rlx-fgd/README.md).
- **`run`** — `Qwen3Runner`, `SamRunner`, … builders for one-call inference.

## Text-to-speech (TTS)

Nine inference crates cover lightweight edge models through multi‑billion‑parameter voice clones. Build GPU binaries with the same feature names as LMs (`metal`, `mlx`, `cuda`, `rocm`, `gpu`, `vulkan`, `all-backends`, `macos-gpu`). Training crates are listed separately below. Cross-backend Whisper/RTF notes: [TTS.md](TTS.md) (see the Cross-backend parity & benchmarks section).

### Models

| Model | Crate | Size | Rate | Weights | Voice modes | Streaming | CLI / `just` | Status |
|---|---|---:|---:|---|---|---|---|---|
| [Qwen3-TTS](crates/rlx-qwen3-tts/README.md) | `rlx-qwen3-tts` | 0.6B | 24 kHz | HF safetensors ([Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base), [CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice)) | ECAPA clone + preset speakers | progressive + batched PCM | `just qwen3-tts`, `jfk_voice_clone` | production — duplex voice chat, HF parity tests |
| [Voxtral-4B-TTS](docker/voxtral-tts/README.md) | `rlx-voxtral-tts` | 4B | 24 kHz | HF safetensors ([Voxtral-4B-TTS-2603](https://huggingface.co/mistralai/Voxtral-4B-TTS-2603)) | preset voices + reference clone (train encoder) | — | `just voxtral-tts` | production — native RLX codec + compiled LM |
| [KittenTTS mini](crates/rlx-kittentts/README.md) | `rlx-kittentts` | ~15M | 24 kHz | native [`kitten_tts_mini_rlx`](crates/kitten_tts_mini_rlx/README.md) bundle or optional ONNX ([KittenML/kitten-tts-mini-0.8](https://huggingface.co/KittenML/kitten-tts-mini-0.8)) | named voices (Jasper, …); IPA or `--features espeak` text | — | `just kittentts`, `just fetch-kittentts` | production — native RLX graph default; optional ORT (`--features onnx`) |
| [KittenTTS 2](crates/rlx-kittentts2/README.md) | `rlx-kittentts2` | 1.7B LM | 24 kHz | [`KittenML/kitten-tts-2`](https://huggingface.co/KittenML/kitten-tts-2) ternary LM (→ lossless `Q2_0` GGUF) + [`chatterbox-turbo`](https://huggingface.co/ResembleAI/chatterbox-turbo) S3Gen | 123 built-in voices + clone from a reference clip, expression tags | — | `just fetch-kittentts2` / `just kittentts2 "…"` / `just kittentts2-clone …` | parity vs PyTorch (CPU/Metal/MLX/wgpu; LM also CUDA/Vulkan), LM + flow + vocoder + cloning + text normalizer + `student_w4` decoder |
| [RLX TTS](crates/rlx-tts/README.md) | `rlx-tts` | FastSpeech2 + WaveRNN h448 | 24 kHz | [`eugenehp/rlx-tts`](https://huggingface.co/eugenehp/rlx-tts) `rlx-tts.rlxp` | product path | — | `just fetch-rlx-tts` / `just tts-demo` | production — packed `.rlxp` + native RLX |
| [Orpheus](crates/rlx-orpheus/README.md) | `rlx-orpheus` | 3B | 24 kHz | GGUF LM + SNAC safetensors | 8 built-in + zero-shot clone (pretrained GGUF) | ~2k-sample PCM chunks | `just orpheus`, `just orpheus-demo` | production — Metal LM + eager or CoreML SNAC |
| [NeuTTS](crates/rlx-neutts/) | `rlx-neutts` | Nano / Air | 24 kHz | llama-tagged GGUF + NeuCodec safetensors | reference-audio clone | — | library API (`NeuTTS::load_with_decoder_on`) | production backbone + eager NeuCodec; no standalone CLI yet |
| [Kyutai TTS 1.6B](crates/rlx-kyutai-tts/README.md) | `rlx-kyutai-tts` | 1.6B | 24 kHz | HF safetensors ([tts-1.6b-en_fr](https://huggingface.co/kyutai/tts-1.6b-en_fr)) | `speaker_wavs` cross-attn conditioning | planned | `just kyutai-tts` | production — DSM generate + Mimi; DepFormer eager |
| [Pocket TTS](crates/rlx-pocket-tts/README.md) | `rlx-pocket-tts` | 1.9M–~300M | 24 kHz | safetensors ([kyutai/pocket-tts-without-voice-cloning](https://huggingface.co/kyutai/pocket-tts-without-voice-cloning); gated [kyutai/pocket-tts](https://huggingface.co/kyutai/pocket-tts) for cloning) | released voice states, WAV cloning | flow LM + streaming Mimi decoder | `just fetch-pocket-tts` then `just pocket-tts` | rlx graphs on every backend; parity vs upstream on CPU/Metal/MLX/wgpu |
| [TinyTTS](crates/rlx-tiny-tts/) / [MeloTTS](crates/rlx-melotts/) | `rlx-tiny-tts` | VITS2 | 44.1 kHz | [`eugenehp/tiny-tts-rlx`](https://huggingface.co/eugenehp/tiny-tts-rlx) `tiny-tts.rlxp` | MALE / FEMALE | — | `just fetch-tiny-tts` / `just melotts-demo` | production — nested graphs; MeloTTS is an alias |
| [Soprano 1.1](crates/rlx-soprano/README.md) | `rlx-soprano` | ~80M | 32 kHz | [`eugenehp/soprano`](https://huggingface.co/eugenehp/soprano) `soprano.rlxp` | single voice | — | `just fetch-soprano` / `just soprano-demo` | production — nested backbone + Vocos; no Hub ONNX |
| [MOSS-TTS-Nano](crates/rlx-moss-nano/README.md) | `rlx-moss-nano` | 0.1B | 48 kHz stereo | [`eugenehp/moss-nano`](https://huggingface.co/eugenehp/moss-nano) `moss-nano.rlxp` | 18 builtin voices | — | `just fetch-moss-nano` / `just moss-nano` | production — hierarchical AR + codec; no Hub ONNX |
| [sanoTTS](crates/rlx-sanotts/README.md) | `rlx-sanotts` | ~1.5M | 22.05 kHz | [`ampixa/sanoTTS`](https://huggingface.co/ampixa/sanoTTS) fp16 voice packs | 7 packs, 3 languages | — | `rlx-sanotts say "…" --voice-dir …` | production — host reference gated against upstream numpy; frame stack + decoder on RLX graph |
| [Fish Audio S2-Pro](crates/rlx-fish/README.md) | `rlx-fish` | 4.5B | 44.1 kHz | HF safetensors + `codec.pth` ([`fishaudio/s2-pro`](https://huggingface.co/fishaudio/s2-pro)) | speaker-tagged dialogue + clone from reference clips | — | `just fetch-fish-s2` / `just fish-s2 "…"` | parity vs PyTorch (full model, greedy frames identical); CPU/Metal/MLX/wgpu; ~5× slower than real time on M4 Pro |
| [Audio8-TTS-Realistic-Air](crates/rlx-fish/README.md) | `rlx-fish` | 0.6B | 44.1 kHz | HF safetensors + `codec.pth` ([`Edge0/Audio8-TTS-Realistic-Air`](https://huggingface.co/Edge0/Audio8-TTS-Realistic-Air)) | 23 languages + clone from a reference clip | — | `just fetch-audio8` / `just audio8 "…"` | parity vs the published PyTorch (full model, greedy frames identical); CPU/Metal/MLX/wgpu/CUDA/ROCm/Vulkan |
| [Fish Audio Drama 3](crates/rlx-fish/README.md) | `rlx-fish` | 35B MoE (FP8 experts) | 44.1 kHz | HF safetensors ([`fishaudio/drama-3`](https://huggingface.co/fishaudio/drama-3), 40 GB) | speaker tags, `[cues]`, clone from reference clips | — | `just fetch-fish-drama3` / `just fish-drama3 "…"` | parity vs PyTorch (4-layer cut + full tower); experts on the host from mapped FP8; ~4 s/frame |
| [HumeAI TADA](crates/rlx-tada/README.md) | `rlx-tada` | 1B | 24 kHz | HF safetensors ([`HumeAI/tada-1b`](https://huggingface.co/HumeAI/tada-1b) + [`HumeAI/tada-codec`](https://huggingface.co/HumeAI/tada-codec)) | zero-shot clone from a reference clip (`.tadaprompt`) | — | `just tada-prompt` / `just tada-speak` | production — Llama-3.2 backbone + flow-matching acoustic/duration head; CPU/Metal/MLX/wgpu/Vulkan/CoreML |
| [Inflect-Nano](crates/rlx-inflect-nano/README.md) | `rlx-inflect-nano` | ~4.6M | 24 kHz | exported safetensors bundle | single speaker | — | `rlx-inflect-nano --text "…"` | production — standalone Rust frontend; vocoder on RLX graph or CoreML (ORT) |

**Training (inference + finetune):**

| Crate | Target | Backends | Entry |
|---|---|---|---|
| `rlx-qwen3-tts-train` | Qwen3-TTS talker LoRA (JFK custom voice) | Metal, MLX | `just qwen3-tts-train-jfk-metal`, `just qwen3-tts-train-jfk-mlx` |
| `rlx-voxtral-tts-train` | Voxtral codec encoder + full-attention LoRA | all GPU backends | `just voxtral-tts-train-production`, [docker runbook](docker/voxtral-tts/README.md) |

### Notable features

| Model | Highlights |
|---|---|
| Qwen3-TTS | `VoiceClone` API, progressive streaming (`StreamMode::Progressive`), duplex voice chat (Whisper + Qwen3 LM), CustomVoice presets, optional `incremental-decode` / `speculative-decode` features |
| Voxtral-4B-TTS | Tekken tokenizer, compiled Ministral LM, reference WAV clone after native encoder training |
| KittenTTS | Smallest footprint; **native RLX default** (`kitten_tts_mini_rlx`); optional ORT via `--features onnx` / `native-fast` for Metal |
| Orpheus | Emotive tags (`<laugh>`, …), SNAC on ANE (`--device coreml`), streaming decode, GGUF Q4_K_M |
| NeuTTS | On-device clone; GGUF backbone via `rlx-llama32`; optional `burn-gpu` NeuCodec |
| Kyutai TTS | Depth-multiplexed Helium + DepFormer, 32 codebooks, en/fr SentencePiece (`rlx_core::sentencepiece`); `KyutaiTtsSession::generate` → Mimi PCM |
| Pocket TTS | Kyutai FlowLM + Mimi; all 27 released configs (7 languages, 2M–24-layer); teacher-forced parity ~1e-5 vs upstream; Rust SentencePiece, token-identical to C++ and HF `tokenizers` |
| TinyTTS / MeloTTS | VITS2 at 44.1 kHz; nested `graphs/*.rlxp`; monotonic alignment in Rust glue |
| Soprano | ~80M Qwen3 AR + Vocos @ 32 kHz; nested `.rlxp`; Whisper-validated |
| MOSS-TTS-Nano | Hierarchical AR codec-LM @ 48 kHz stereo; 18 builtin voices; nested `.rlxp` |
| Inflect-Nano | FastSpeech-style acoustic + Snake HiFi-GAN vocoder; full G2P frontend in Rust |

### Backends

Legend: ✅ supported · ⚠️ partial (host fallback, ORT EP, or opt-in feature) · ❌ not wired

| Model | cpu | metal | mlx | cuda | rocm | wgpu | vulkan | Notes |
|---|---|---|---|---|---|---|---|---|
| Qwen3-TTS | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | Progressive speech decode uses CPU on Metal/MLX (GPU prefix-length mismatch) |
| Voxtral-4B-TTS | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | `--device` on all backends; compiled LM path |
| KittenTTS (native, default) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | `kitten_tts_mini_rlx`; discrete wgpu/Vulkan wave-capped — [NATIVE.md](crates/rlx-kittentts/NATIVE.md) |
| KittenTTS (ONNX optional) | ✅ | ⚠️ | ❌ | ⚠️ | ⚠️ | ⚠️ | ❌ | `--features onnx`; ONNX Runtime execution providers |
| Orpheus LM | ✅ | ✅ | ⚠️ | ✅ | ✅ | ⚠️ | ⚠️ | wgpu/Vulkan: CPU GGUF prefill+decode; MLX opt-in (`ORPHEUS_MLX_KV=1`) |
| Orpheus SNAC | ✅ | — | — | — | — | — | — | Eager CPU default; CoreML ANE with `--features coreml` |
| NeuTTS LM | ✅ | ✅ | ⚠️ | ✅ | ✅ | ⚠️ | ⚠️ | Same routing as `rlx-llama32` / GGUF packed rules |
| NeuTTS codec | ✅ | — | — | — | — | ⚠️ | — | Eager ndarray; optional Burn wgpu (`burn-gpu`) |
| Kyutai TTS | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | Temporal LM on RLX; DepFormer eager; Mimi decode |
| Pocket TTS | ✅ | ✅ | ✅ | ⚠️ | ⚠️ | ✅ | ⚠️ | rlx graphs; parity-tested on CPU, Metal, MLX, wgpu; CUDA/ROCm/Vulkan built but not run |
| TinyTTS | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | `--device ane` with `--features coreml` |
| Inflect-Nano | ✅ | ✅ | ✅ | ⚠️ | ⚠️ | ✅ | ❌ | Vocoder RLX graph; CoreML via static-shape ORT (`--features coreml`) |

Quick checks: `just test-qwen3-tts-parity`, `just test-kittentts-e2e`, `just test-orpheus-whisper`, `just test-voxtral-tts-codec`, `cargo test -p rlx-inflect-nano --features all-backends`.

Per-model runbooks: [Qwen3-TTS](#qwen3-tts), [Voxtral TTS](#voxtral-tts), and crate READMEs in [Per-crate READMEs](#per-crate-readmes).

## Install

```toml
[dependencies]
rlx-models = "0.2.20"
```

HF-hub download:

```toml
rlx-models = { version = "0.2.20", features = ["hf-download"] }
```

Workspace and published model crates are **0.2.20**, pinned to upstream **`rlx*`** **0.2.20** on crates.io (`[workspace.dependencies]`). Local sibling `../rlx`: `cp .cargo/config.toml.example .cargo/config.toml` (gitignored).

## Quickstart — embeddings

```rust
use rlx_models::embed::{Pooling, RlxEmbed};

let mut model = RlxEmbed::from_pretrained("sentence-transformers/all-MiniLM-L6-v2")?;
let hidden = model.forward(&[("input_ids", &ids), ("attention_mask", &mask)], 1, 16)?;
```

## High-level runner API

`rlx_models::run` exposes builder-style entry points (also `rlx::run` in the monorepo):

```rust
use rlx_models::run::{Qwen3Runner, Precision};
use rlx_runtime::Device;

let mut runner = Qwen3Runner::builder()
    .weights("Qwen3-0.6B-Q4_K_M.gguf")
    .device(Device::Metal)
    .max_seq(128)
    .precision(Precision::F32)
    .max_memory_gb(16.0)
    .stream(true)
    .use_mtp(false)
    .packed_weights(false)
    .build()?;

runner.generate(&prompt_ids, 32, |tok| print!("{tok} "))?;
```

**Packed weights** (large GGUF on limited RAM — CPU-only, memory-frugal, slower):

```rust,ignore
let mut runner = Qwen3Runner::builder()
    .weights("Qwen3-14B-Q4_K_M.gguf")
    .packed_weights(true)
    .max_seq(128)
    .build()?;
runner.generate(&prompt_ids, 16, |tok| print!(" {tok}"))?;
let logits = runner.predict_logits(&prompt_ids)?;
```

Format (`safetensors` vs `gguf`) is auto-detected. SAM uses `SamRunner::builder(SamArch::Sam2)`.

CLI equivalent:

```sh
just qwen3 -- --weights Qwen3-14B-Q4_K_M.gguf --packed --max-seq 128 --max-tokens 16 --prompt-ids 1,17,42
# or: cargo run -p rlx-qwen3 --bin rlx-qwen3 --release -- …
```

## Adding a new model

Borrowed from Max's four-file layout; each architecture is a workspace crate `crates/rlx-<name>/`.

### 1. Create the crate

Root `Cargo.toml`:

```toml
# [workspace.members]
"crates/rlx-myarch",

# [workspace.dependencies]
rlx-myarch = { path = "crates/rlx-myarch" }
```

Depend on `rlx-core`, `rlx-ir`, `rlx-flow`, `rlx-runtime` as needed.

### 2. Source layout

```text
crates/rlx-myarch/src/
├── lib.rs
├── arch.rs       # ArchSpec registration (optional)
├── config.rs     # HF config.json
├── weights.rs    # HF → RLX name map
├── builder.rs    # graph construction
├── flow.rs       # compile helpers (optional split)
└── cli.rs        # pub fn run(args: &[String])
```

`arch.rs` registers with `rlx_core::arch_registry`. `weights.rs` holds rename rules; `builder.rs` emits IR. Reference: `crates/rlx-qwen3`.

### 3. Facade re-export

In `crates/rlx-models/src/lib.rs`:

```rust
pub mod myarch {
    pub use rlx_myarch::*;
}
```

### 4. CLI (optional)

- `cli.rs` + `[[bin]] name = "rlx-myarch"`
- Register in `crates/rlx-models/src/bin/rlx_run.rs`: `register_cli("myarch", "…", rlx_myarch::cli::run)`
- Add a `just` recipe in `justfile` (optional)

### 5. High-level runner (optional)

Put `MyArchRunner` in the model crate; re-export from `crates/rlx-models/src/run.rs`.

Legacy flat modules (`rlx-bert`, `rlx-nomic`) stay as-is until they grow — use this layout for **new** architectures.

## Interpretability — the Jacobian lens

`rlx-jlens` reads out what an internal activation is *disposed to make the model
say*:

```text
lens_l(h) = unembed( J_l · h ),   J_l = E[ ∂h_final / ∂h_l ]
```

Unlike a logit lens — which decodes a mid-layer residual as if the remaining
layers were the identity — the transport accounts for what the rest of the stack
would have done to it. `J_l` is one `[d_model, d_model]` matrix per layer,
prompt-independent: **fit once, apply anywhere**. A native port of the reference
implementation for *Verbalizable Representations Form a Global Workspace in
Language Models*, checked against it entry-for-entry (relF 1.3–2.8e-6).

On Qwen3.5-0.8B the lens has " Paris" as top-1 from **layer 16** while the plain
logit lens is still saying " capital" at 22:

```bash
cargo run -p rlx-jlens --features qwen35,qwen35-tokenizer,metal --release \
    --example lens_readout -- --device metal --every 2 \
    --prompt "Fact: The capital of Japan is Tokyo. Fact: The capital city of France is"
```

### Vision-language, in one command

Image patches are spliced into the LM's own residual stream, so the lens applies
unchanged and the readout is the model's own vocabulary. `vl_report.rs` fits a
Qwen2.5-VL and writes every figure from a single model load:

```bash
cargo run -p rlx-jlens --features qwen25-vl,metal --release --example vl_report -- \
    --device metal --out ./report \
    --mmproj .../mmproj-Qwen2.5-VL-3B-Instruct-f16.gguf \
    --image crates/rlx-locateanything/fixtures/sample.jpg
```

| output | what it shows |
|---|---|
| `1_attention_by_layer.png` | where the answer position looks, **every** layer |
| `2_mask_<word>_by_layer.png` | where each probe word is supported, per fitted layer |
| `report.txt` | attention table, transported top-1 per text position, patch segmentation |

### Adding a model

Implement `model::LensModel` — hand back a graph whose input is a residual
stream and whose output is a residual stream — and the estimator, fitting loop
and readout work unchanged. Four implementations ship, deliberately spanning both
axes the interface abstracts (GGUF vs safetensors, hybrid vs dense vs ViT vs VLM):

```bash
cargo test -p rlx-jlens --features qwen35      # hybrid delta-net/attention, GGUF
cargo test -p rlx-jlens --features qwen3       # dense attention-only, HF safetensors
cargo test -p rlx-jlens --features qwen25-vl   # vision-language
```

Fitting runs on CPU, Metal, MLX, CUDA and ROCm (all agreeing with CPU to ~1e-7);
*applying* a fitted lens is a forward pass and a `d × d` matvec, so any backend
can read through one. Full write-up, including the backend bugs a Jacobian fit
turned out to be unusually good at finding, in
[crates/rlx-jlens/README.md](crates/rlx-jlens/README.md).

## Compile profiles (tier-1)

Compile through tier-1 profiles, not bare `Session::compile(graph)`:

| Model | Profile helper | Optional file next to weights |
|---|---|---|
| Qwen3 | `flow_util::compile_graph_qwen3_prefill_with_params` | `qwen3.rlx.toml` |
| Qwen3.5 | `compile_support::compile_qwen35_prefill` / `compile_qwen35_decode` | `qwen35.rlx.toml` |
| SAM / SAM3 | `flow_util::compile_graph_sam_with_params` | `sam.rlx.toml` |
| Encoders | `flow_util::compile_graph_encoder_with_params` | — |

Synthetic Qwen3.5 weights for CPU checks: `rlx_models::qwen35::synth` (`tiny_cfg`, `medium_cfg`, `bench_cfg`, …).

```sh
just test-quick
# cargo test -p rlx-models --test qwen35_forward_check --test compile_profile_quick_check
```

Real-GGUF / backend checks: set `QWEN35_GGUF_PATH` (LMs) or vision env vars (`SAM3_GGUF_PATH`, `DINOV2_GGUF_PATH`, `FLUX_GGUF_PATH`, `W2V_BERT_GGUF_PATH`). Drain: `cargo test -p rlx-models --test vision_gguf_load --release`. Compile quick check: `cargo test -p rlx-models --test vision_gguf_compile --release` (SAM3 also needs `VISION_GGUF_COMPILE=1`; W2V-BERT needs `RLX_W2V_BERT_DIR` with `config.json`). FLUX: `cargo test -p rlx-models --test flux2_gguf_runner_quick_check --release` (`FLUX_GGUF_PATH` / `FLUX_MODEL_ROOT`; optional `FLUX_VAE_DIR` for VAE encode). Q4_0 fused matmul: `cargo test -p rlx-models --test gguf_legacy_quant_matmul --release`; Metal parity: `GGUF_LEGACY_METAL_PARITY=1` with `--features metal`. Enable `metal` / `mlx` / `cuda` / `parity-llama` per test file where noted.

## Settings (`RLX_*`)

Every `RLX_*` variable is read and written through `rlx_ir::env`
(`var`, `var_result`, `flag`, `parse_or`, `set`, `remove`), never `std::env`
directly. A code override (`rlx_ir::env::set`) wins over the process
environment, so a setting made in code reaches every reader; and in the
browser, which has no process environment, `rlx-models-web`'s
`set_setting(key, value)` is the way to change one. Helpers handed a key at
run time that may also be a foreign name (`HF_TOKEN`, `CUDA_PATH`) use
`rlx_ir::env::read` / `read_os`, which route only `RLX_*` keys through the
overrides. Build scripts keep `std::env` (they read Cargo's environment).
Upstream names are catalogued in `../rlx/docs/rlx-env-vars.md`
(`just check-rlx-env-vars` there).

## Qwen3

Prefill + decode on all seven standard backends (CPU, Metal, MLX, CUDA, ROCm, WGPU, Vulkan). Enable matching features at build time (`cargo build -p rlx-qwen3 --features all-backends`). Synthetic checks: `just features=all-backends test-qwen3-backends`. Parity: 100% top-1 vs HF (`tests/qwen3_parity.rs`).

### Safetensors

```rust
use rlx_models::qwen3::{Qwen3Config, build_qwen3_graph_sized_last_logits};
use rlx_models::weight_map::WeightMap;
use rlx_runtime::Device;

let cfg = Qwen3Config::from_file("weights/Qwen3-0.6B/config.json".as_ref())?;
let mut wm = WeightMap::from_file("weights/Qwen3-0.6B/model.safetensors")?;
let (graph, params) = build_qwen3_graph_sized_last_logits(&cfg, &mut wm, 1, 128, false)?;
let mut compiled = rlx_models::flow_util::compile_graph_qwen3_prefill_with_params(
    Device::Metal, graph, params,
)?;
```

### GGUF

```rust
use rlx_models::weight_loader::GgufLoader;
let mut wm = GgufLoader::from_file("Qwen3-0.6B-Q4_K_M.gguf")?;
// same compile + run as safetensors
```

Demo: `just example-qwen3-gguf -- path/to/model.gguf`. Verified vs `unsloth/Qwen3-0.6B-GGUF` (cosine ≈ 0.976 vs F32 safetensors on Q4_K_M).

**Directories with several `.gguf` files:** pass `ResolveWeightsOptions { prefer_gguf_substring: Some("Q4_K_M"), .. }` or `gguf_index: Some(0)` (see `rlx_core::gguf_support`). Multi-part split GGUF (`split.count` > 1) auto-merges when all shards sit in the same directory; otherwise `rlx-inspect` lists missing parts.

### Weights API (model-agnostic loader)

**`rlx_core::weights`** only handles paths, file formats, and drain policy. It does **not** know about Qwen, FLUX, BERT, etc.

```rust
use rlx_core::weights::{self, LoadOpts};

let (path, map) = weights::open_map("weights/")?;
let (path, map) = weights::open_map_with(LoadOpts::map().prefer_q4_k_m(), "weights/")?;
let loaded = weights::open_with(LoadOpts::loader(), "model.gguf")?; // packed take / MTP
```

**Model-specific policy** belongs in each runner:

```rust
use rlx_core::{load_weight_map, gguf_validate_arch, EMBED_GGUF_ARCHES, DINOV2_GGUF_ARCHES};

// One call: resolve path, validate arch on .gguf, drain to F32 map
let map = load_weight_map(path, DINOV2_GGUF_ARCHES)?;

// Or split validate + open (embed / custom drain policy)
gguf_validate_arch(&path, EMBED_GGUF_ARCHES)?;
let (_path, map) = weights::open_map(path)?;
```

| Layer | Responsibility |
|-------|----------------|
| `weights` / `weight_registry` | `.gguf` / `.safetensors`, resolve dir, custom extensions |
| `gguf_validate_arch`, `assert_gguf_family` | Optional arch guard in **your** crate |
| `register_gguf_tensor_resolver` | HF ↔ `blk.*` / prefix strip per checkpoint layout |
| `BertConfig::from_gguf`, `Flux2Config::from_gguf` | Hyperparameters from metadata |

**Inspect:** `rlx-inspect path [--prefer Q4_K_M] [--json]` — directory listing, split-part hints, runner suggestions. `rlx-inspect scan [--query …]` / `rlx-inspect resolve <query>` / `just weights-scan` — discover weights in local LLM app caches.

**CLI:** LM / FLUX binaries accept `--prefer-quant` and `--gguf-index` (via `rlx_cli::resolve_weights_cli`); default quant preference is `Q4_K_M` in multi-file dirs.

**Splits:** Multi-part GGUF (`split.count` > 1) auto-merges when all parts are in the same directory; otherwise `rlx-inspect` lists missing shards.

**Legacy quants:** `Q4_0` / `Q8_0` support packed `DequantMatMul` on **CPU** and **Metal** (fused MSL dequant+matmul, 32-element blocks). Set `RLX_DISABLE_METAL_DEQUANT_GPU=1` to force host dequant on Metal GPUs.

**Q4_K CPU decode fast path (opt-in):** By default, CPU Q4_K decode matmuls (`m == 1`) route to the cached-F32 + Accelerate/AMX path. For **wide** matmuls (LM head, large FFN) the parallel int8 (Q8·Q4_K) kernel is faster — measured ~3× at `n ≈ 128k` (tie near `n ≈ 3k`, AMX ahead below). Set `RLX_Q4K_FUSED_MIN_N=<n>` (e.g. `4096`) to route decode GEMVs with output width `≥ n` to that kernel — **~15–25% faster CPU decode** on Q4_K models (LFM2.5, Qwen, Llama, …). Trade-off: the fused path quantizes the *activation* to Q8_K (llama.cpp-style), so it is **not** bit-identical to the F32 path and can flip occasional near-tie greedy tokens; left **disabled by default** to preserve F32 decode fidelity (and decode↔prefill parity). Bandwidth-bound at large `n`, so an SDOT/dotprod kernel wouldn't add more.

**Example:** `cargo run -p rlx-models --example custom_weight_format`

### macOS arm64

Metal lowers to MPSGraph (per shape). Env toggles:

| env var | effect |
|---|---|
| `RLX_DISABLE_MPSGRAPH=1` | per-op Metal thunks |
| `RLX_DISABLE_MPSGRAPH_EXECUTABLE=1` | JIT MPSGraph |
| `RLX_MPSGRAPH_PARAM_CONST=1` | bake weights into executable |
| `RLX_QWEN3_F16_LM_HEAD=1` | F16 final matmul |
| `RLX_MPSGRAPH_TRACE=1` | print lowering blockers |

Harness: `examples/qwen3_matrix.rs`.

## MiniCPM5

[openbmb/MiniCPM5-1B](https://huggingface.co/openbmb/MiniCPM5-1B) — 1B Llama decoder (GQA, RoPE, SwiGLU). Implemented in `rlx-minicpm5` on top of `rlx-llama32` with HF `config.json` / GGUF arch checks. **Full runbook:** [crates/rlx-minicpm5/README.md](crates/rlx-minicpm5/README.md).

### Download

```sh
just fetch-minicpm5                              # safetensors → /tmp/rlx-weights/MiniCPM5-1B
just fetch-minicpm5-gguf Q4_K_M                  # GGUF → …/MiniCPM5-1B-GGUF
```

### CLI

Uses the same flags as `rlx-llama32` (`--weights`, `--device`, `--prompt-ids`, `--tokenizer`, `--packed`, `--max-seq`, `--max-tokens`, …). Build with `tokenizer` for decode:

```sh
W=/tmp/rlx-weights/MiniCPM5-1B/model-00000-of-00001.safetensors

just minicpm5 -- --weights "$W" --device cpu --prompt-ids 1,42,314 --max-tokens 16

# GGUF packed prefill (CPU + Metal native; MLX/wgpu/CUDA use CPU execution path today):
just minicpm5 -- --weights /tmp/rlx-weights/MiniCPM5-1B-GGUF/MiniCPM5-1B-Q4_K_M.gguf \
  --packed --device metal --prompt-ids 1,42 --max-tokens 8
```

### Chat (HF template)

```sh
pip install transformers
just fetch-minicpm5
just minicpm5-chat "What is 2+2? Answer in one sentence."
```

`minicpm5_chat.py` tokenizes with the official template, then runs `rlx-minicpm5` (defaults to **CPU** for reliable KV decode on macOS arm64).

### Library

```rust
use rlx_minicpm5::MiniCpm5Runner;
use rlx_runtime::Device;

let mut runner = MiniCpm5Runner::builder()
    .weights("/tmp/rlx-weights/MiniCPM5-1B/model-00000-of-00001.safetensors")
    .device(Device::Cpu)
    .max_seq(512)
    .build()?;
let logits = runner.predict_logits(&[1, 42, 314])?;
```

Example: `just example run_minicpm5 --release` (or `cargo run -p rlx-models --example run_minicpm5 --release`).

### Tests

| Command | What |
|---------|------|
| `just test-minicpm5-parity-full` | RLX vs PyTorch (safetensors, needs weights) |
| `just test-minicpm5-backends-all` | Synthetic 1B-shaped graph, all backends |
| `just test-minicpm5-gguf-backends` | Real Q4_K_M GGUF packed prefill |
| `../rlx/rig.sh test-minicpm5` | Remote rig: CPU + CUDA + WGPU on Windows/WSL (after `sync` + `sync-minicpm5-gguf`) |
| `just bench-minicpm5-real --device cpu` | Wall-clock prefill/decode on 1B weights |

Multiplexer: `cargo run -p rlx-models --bin rlx-run --features tokenizer -- minicpm5 --weights …`.

## TinyLlama

[TinyLlama/TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) — 1.1B Llama-2-style decoder (2048 hidden, 22 layers, vocab 32000). Implemented in `rlx-tinyllama` on top of `rlx-llama32`. **Full runbook:** [crates/rlx-tinyllama/README.md](crates/rlx-tinyllama/README.md).

### Download

```sh
just fetch-tinyllama                              # safetensors → /tmp/rlx-weights/TinyLlama-1.1B-Chat-v1.0
just fetch-tinyllama-gguf Q4_K_M                  # GGUF → …/TinyLlama-1.1B-GGUF (TheBloke)
```

### CLI

Same flags as `rlx-llama32`. Build with `tokenizer` for decode; pass `tokenizer.json` for text (GGUF SentencePiece alone is not enough):

```sh
W=/tmp/rlx-weights/TinyLlama-1.1B-Chat-v1.0/model-00001-of-00003.safetensors

just tinyllama -- --weights "$W" --device cpu --prompt-ids 1,42,314 --max-tokens 16

just tinyllama -- --weights /tmp/rlx-weights/TinyLlama-1.1B-GGUF/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf \
  --packed --device metal --prompt-ids 1,42 --max-tokens 8
```

### Tests

| Command | What |
|---------|------|
| `just test-tinyllama-gguf-backends` | Real Q4_K_M GGUF packed prefill vs CPU |
| `just test-tinyllama-backends-all` | Synthetic 1.1B-shaped graph, all backends |
| `just test-tinyllama-real` | Safetensors config + runner build |

## Whisper

OpenAI Whisper ASR in `rlx-whisper` with native Rust segment timestamps, optional word alignment (DTW or Wav2Vec2 CTC), Silero VAD chunking, and speaker diarization — no Python runtime. Runbook: [crates/rlx-whisper/README.md](crates/rlx-whisper/README.md).

### Subtitles and word timestamps

```bash
just fetch-whisper fetch-whisper-bench
just whisper-subtitles   # JFK → SRT with segment + DTW word times
just bench-whisper-subtitles -- --device metal --modes timestamps+dtw --runs 3
just bench-whisper-subtitles-all-backends -- --modes timestamps+dtw
```

CLI flags on `rlx-whisper`:

| Flag | Purpose |
|------|---------|
| `--timestamps` | Parse `<\|M.SS\|>` tokens → structured `WhisperTranscript` |
| `--word-align dtw\|wav2vec2` | Word-level times (DTW default; Wav2Vec2 optional) |
| `--silero-vad` | Chunk long audio with `rlx-vad` Silero |
| `--diarize` | Speaker labels via `rlx-diarize` |
| `--max-region-batch N` | Batched VAD-region encode width |
| `--output PATH` | Write SRT, VTT, TSV, or JSON |

Library API:

```rust
use rlx_whisper::{WhisperPipeline, WhisperPipelineOpts, WordAlignMode, WhisperRunner};

let runner = WhisperRunner::builder()
    .weights("model.safetensors")
    .device(rlx_runtime::Device::Metal)
    .timestamps(true)
    .mel_frames_for_pcm(&pcm)
    .build()?;

let mut pipeline = WhisperPipeline::new(runner, WhisperPipelineOpts {
    word_align: WordAlignMode::Dtw,
    use_silero_vad: true,
    max_region_batch: 4,
    ..Default::default()
});
let transcript = pipeline.run(&pcm)?;
```

### Device routing (Metal)

| Stage | Device |
|-------|--------|
| Mel encoder | Metal |
| Cross / prefill / bucketed decode | CPU (parity gate) |
| DTW align-hidden | Metal |

On JFK + whisper-tiny (~11 s), `timestamps+dtw` is ~3.3 s total on Metal (RTF ~0.30) vs ~4.4 s on CPU; word alignment drops from ~580 ms to ~120 ms with the GPU align-hidden graph.

### Features

| Feature | Enables |
|---------|---------|
| `timestamps` (default) | Segment parse + SRT/VTT/JSON export |
| `word-dtw` | Cross-attention + DTW word alignment |
| `word-w2v` | `rlx-wav2vec2-asr` CTC forced alignment |
| `silero-vad` | Silero VAD chunking |
| `diarize` | `rlx-diarize` speaker labels |
| `whisper-subtitles` (`rlx-models`) | Full stack for examples/tests |

### Tests and benches

| Command | What |
|---------|------|
| `just test-whisper-timestamps` | Segment parse, DTW units, wav2vec2/diarize crates |
| `just test-whisper-e2e` | Greedy decode vs reference (needs weights) |
| `just bench-whisper-subtitles` | Pipeline latency (ASR / align / Silero / diarize) |
| `just bench-whisper-subtitles-all-backends` | Same bench on CPU, Metal, CUDA, MLX, … |

## LocateAnything

[NVIDIA LocateAnything-3B](https://huggingface.co/nvidia/LocateAnything-3B) — MoonViT vision + `mlp1` projector + Qwen2.5-3B with MTP box decoding. Crate: `rlx-locateanything`; runbook: [crates/rlx-locateanything/README.md](crates/rlx-locateanything/README.md).

```bash
just fetch-locateanything
export RLX_LOCATEANYTHING_DIR=.cache/locateanything/LocateAnything-3B

just test-locateanything-checkpoint
just locateanything-demo   # bundled sample in rlx-locateanything/fixtures/sample.jpg
just locateanything -- --model-dir $RLX_LOCATEANYTHING_DIR \
  --image page.png --task ground-single --phrase "red backpack" \
  --generation-mode hybrid --device cpu
```

| Command | What |
|---------|------|
| `just test-locateanything-backends` | Synthetic projector + LM on all RLX backends |
| `just test-locateanything-moonvit-backends` | Compiled MoonViT on GPU backends |
| `just test-locateanything-parity` | Full tensor + MTP decode + RLX/HF processor prompts + tasks + slow/fast/hybrid `generate()` vs HF (28 tests; real JPEG fixture) |
| `just test-locateanything-parity-real` | Real-photo subset (`fixtures/sample.jpg`; `RLX_LOCATEANYTHING_IMAGE` optional) |
| `just locateanything-demo` | Quick ground on bundled sample (no `--image`) |
| `just bench-locateanything-backends` | E2E timing per backend; **one subprocess per backend** by default (avoids OOM). Single backend: `--device wgpu --no-isolate` |

Weights are HF safetensors only (770 tensors: vision / projector / `language_model.*`).

## Jina-OCR-v1

[jinaai/jina-ocr-v1](https://huggingface.co/jinaai/jina-ocr-v1) — a DeepSeek-OCR derivative sharing Unlimited-OCR's architecture and tensor names, so `rlx-jina-ocr` reuses `rlx-unlimited-ocr`'s DeepEncoder, projector and compiled MoE decoder. What differs is all silent when wrong: **full causal attention** (no `sliding_window` key, where Unlimited-OCR sets 128), **`rope_theta = 1e6`**, a `<|User|>:` chat template with **no BOS**, `max_num = 9` tiling, and a 1024-token n-gram window with `<td>` whitelisted. Runbook: [crates/rlx-jina-ocr/README.md](crates/rlx-jina-ocr/README.md).

Verified on real weights (CPU): rlx reproduces the reference implementation's greedy output token for token and transcribes correctly. Getting there surfaced **two pre-existing silent bugs in the shared compiled decoder** that made it wrong for Unlimited-OCR too — a rank-4 BHSD `Op::Rope` that wrote almost nothing, and an MoE router that gathered expert weights with ONNX `Gather` instead of `take_along_axis`; both are fixed. Five backends (cpu/metal/mlx/wgpu/vulkan) now return **token-identical** output; eight silent bugs were fixed to get there, spanning cpu/metal/mlx/vulkan/wgpu — including one rank-4 RoPE defect shared by three backends, MLX reading strided views linearly, and wgpu indexing the RoPE tables by the wrong stride under partial rotation.

```bash
just fetch-jina-ocr
# optional: export RLX_JINA_OCR_DIR=/path/to/snapshot

just jina-ocr -- --image page.png --device auto
```

Model weights are CC BY-NC 4.0 (non-commercial).

## Unlimited-SVG

[baidu/Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) redraws an image as a structured, editable SVG. Same architecture and tensor names as Unlimited-OCR, so `rlx-unlimited-svg` reuses `rlx-unlimited-ocr`; it pins full causal attention, one 2048 × 2048 view (1057 image tokens), the `<image> SVG:` prompt, greedy decode up to 30 000 tokens and alpha composited onto white. Against the checkpoint's own code (transformers 4.46.3, float32) the greedy output is identical for the whole document — 1824 of 1824 tokens on the card's logo, from the original PNG (the letterbox is Pillow's, bit for bit). Runbook: [crates/rlx-unlimited-svg/README.md](crates/rlx-unlimited-svg/README.md).

```bash
just fetch-unlimited-svg
just features=metal unlimited-svg -- --image in.png --out out.svg --device metal
```

## Unlimited-OCR

[baidu/Unlimited-OCR](https://huggingface.co/baidu/Unlimited-OCR) — SAM-ViT-B + CLIP-L/14 deep encoder, linear projector, DeepSeek-V2 MoE LM with ring-window decode. Crate: `rlx-unlimited-ocr`; runbook: [crates/rlx-unlimited-ocr/README.md](crates/rlx-unlimited-ocr/README.md). Vision stays host-f32; MoE LM compiles on RLX backends. Host pack defaults to **`--lm-precision auto`** (F32→F16→Q8→Q4 by RAM); Q8/Q4 stay packed in IR.

```bash
just fetch-unlimited-ocr
# optional: export RLX_UNLIMITED_OCR_DIR=/path/to/snapshot

just unlimited-ocr -- --image page.png --device auto
just unlimited-ocr -- --image page.png --mode base --lm-precision q8_0
just unlimited-ocr -- --images page1.png,page2.png
just unlimited-ocr -- --pdf document.pdf --max-tokens 8192
```

| Command | What |
|---------|------|
| `just fetch-unlimited-ocr` | Download checkpoint into Hugging Face cache |
| `just unlimited-ocr -- …` | Single / multi / PDF OCR CLI |
| `just unlimited-ocr-metal -- …` | Same with Metal feature build |
| `just test-unlimited-ocr-backends` | Tiny MoE compile+run (incl. Q8/Q4 packed IR) |
| `just test-unlimited-ocr-token-parity` | Full-checkpoint greedy tokens vs CPU (env-gated) |
| `just test-unlimited-ocr-parity` | Checkpoint inventory + tokenizer + greedy e2e (HF Python optional) |
| `just bench-unlimited-ocr-lm-precision` | Host MiB / latency / accuracy vs F32 |

## Qwen3-TTS

[Qwen3-TTS-12Hz-0.6B](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) — native Rust voice clone and CustomVoice synthesis in `rlx-qwen3-tts`. Full runbook: [crates/rlx-qwen3-tts/README.md](crates/rlx-qwen3-tts/README.md).

### Download and clone

```bash
just fetch-qwen3-tts-base
export RLX_QWEN3_TTS_DIR=.cache/qwen3-tts/Qwen3-TTS-12Hz-0.6B-Base

cargo build -p rlx-qwen3-tts --release --features macos-gpu --bin jfk_voice_clone
./target/release/jfk_voice_clone \
  --model-dir $RLX_QWEN3_TTS_DIR \
  --ref-wav assets/jfk/jfk_voice_clone.wav \
  --target-text "Hello from native Rust TTS." \
  --out-wav /tmp/hello.wav --device metal
```

### Duplex voice chat

Mic WAV → Whisper → Qwen3-0.6B → progressive TTS (JFK clone). Bundled roundtrip audio under `crates/rlx-qwen3-tts/examples/audio/`.

```bash
just fetch-qwen3 && just fetch-whisper-base   # LM + ASR weights
just voice-chat-demo                          # → /tmp/voice_chat_roundtrip/
```

`--turbo` preloads all models, streams LM tokens, and uses batched TTS by default (`--streaming-tts` for progressive partial-decode). Measured stop-speaking → first audio ≈ **5.1 s** on macOS arm64 (see [voice_chat_latency.svg](crates/rlx-qwen3-tts/examples/charts/voice_chat_latency.svg)).

### Streaming API

[`VoiceClone::generate_stream`](crates/rlx-qwen3-tts/README.md#live-streaming-api) supports `StreamMode::Batched` (lossless chunking of full `generate()`) and `StreamMode::Progressive` (codec frames decoded during AR). Progressive speech decode uses CPU on Metal/MLX (GPU prefix-length mismatch); CUDA and other backends use GPU speech decode when available.

### Tests

| Command | What |
|---------|------|
| `just test-qwen3-tts-parity` | Codec frames + speech decode vs reference (`RLX_QWEN3_TTS_DIR`) |
| `just features=all-backends test-qwen3-tts-backends` | Talker prefill/decode per backend |
| `just features=all-backends test-qwen3-tts-streaming` | Streaming PCM parity (batched + progressive) |
| `just qwen3-tts-vivian-demo` | CustomVoice preset speaker → `/tmp/vivian-demo.wav` |

Env: `RLX_QWEN3_TTS_CP_EAGER=1` / `RLX_QWEN3_TTS_SPEECH_EAGER=1` force CPU paths; `RLX_QWEN3_TTS_TIMING=1` prints stage breakdown.

## Voxtral TTS

[Mistral Voxtral-4B-TTS-2603](https://huggingface.co/mistralai/Voxtral-4B-TTS-2603) — native Rust inference in `rlx-voxtral-tts`, voice-clone training in `rlx-voxtral-tts-train`. Full runbook: [docker/voxtral-tts/README.md](docker/voxtral-tts/README.md).

### Download and synthesize

```bash
just fetch-voxtral-tts
export RLX_VOXTRAL_TTS_DIR=.cache/voxtral/Voxtral-4B-TTS-2603

just voxtral-tts-prepare-voices
just voxtral-tts -- --model-dir $RLX_VOXTRAL_TTS_DIR \
  --text "Hello world" --voice neutral_female -o out.wav
```

### Voice cloning (native RLX training)

Public checkpoints omit the codec **encoder**. Train it in RLX, inject into `consolidated.safetensors`, then synthesize from a reference WAV:

```bash
# Optional manifest (transcript field improves ASR auxiliary loss):
just voxtral-tts-train-manifest -- --wav-dir ./wavs --out ./wavs/manifest.json

PRODUCTION=1 just features=all-backends voxtral-tts-train-production -- \
  --model-dir $RLX_VOXTRAL_TTS_DIR --wav-dir ./wavs \
  --manifest ./wavs/manifest.json --out-dir ./out/train --device auto

just voxtral-tts -- --model-dir $RLX_VOXTRAL_TTS_DIR \
  --reference-wav ./ref.wav --text "Hello from my voice" -o cloned.wav
```

Periodic checkpoints during long runs: `CHECKPOINT_EVERY=500`. Resume: `--resume-weights ./out/train/encoder/encoder_step_5000.safetensors --resume-step 5000`. Rig validation: `RLX_VOXTRAL_TTS_TRAIN_RIG=1 RLX_VOXTRAL_TTS_REF_WAV=./ref.wav just test-voxtral-tts-train-synthesize-rig` (reports mel similarity).

### Tests

| Command | What |
|---------|------|
| `just test-voxtral-tts-train` | Train crate unit + integration tests |
| `just test-voxtral-tts-train-backends` | Encoder/LoRA backward compile on all GPU backends |
| `just test-voxtral-tts-codec` | Codec round-trip |
| `just test-voxtral-tts-native-parity` | Native vs Docker reference export |

## AEC (acoustic echo cancellation)

[`rlx-aec`](crates/rlx-aec/README.md) — pure Rust **16 kHz** FDAF-NLMS (`rlx-fft` / `rustfft`) + optional per-bin RLX residual mask. Pre-ASR front-end for duplex voice chat.

```sh
cargo run -p rlx-aec --release -- \
  --mic-wav echoed_mic.wav --ref-wav speaker_ref.wav --out-wav cleaned.wav
just test-aec
just bench-aec
just bench-aec-parity   # Rust + Python NLMS baseline → /tmp/aec_compare.csv
```

Voice chat: `cargo run -p rlx-qwen3-tts --example bidirectional_voice_chat -- … --aec` feeds TTS playback into the far-end reference ring.

## VAD (Earshot + Silero)

[`rlx-vad`](crates/rlx-vad/README.md) — 16 kHz voice activity detection with **embedded weights** (no ONNX Runtime):

- **Earshot** — `weights/earshot_weights.bin` (~75 KiB)
- **Silero** — `weights/silero_vad_16k.safetensors` (~1.2 MiB), exported from official `silero_vad.onnx` 16 kHz branch

```sh
cargo run -p rlx-vad --release -- --backend silero --wav audio16k.wav
cargo run -p rlx-vad --example jfk_bench --release
cargo test -p rlx-vad
```

Regenerate Silero embed: `python3 scripts/export_silero_onnx_weights.py …` (see crate README).

Shared loader: `rlx_core::embedded_safetensors::EmbeddedSafetensors`.

## Wake-word

First-party product [`rlx-wakeword`](crates/rlx-wakeword/README.md): event API (20–40 ms hops), multi-phrase train/pack, optional VAD + speaker-id, ternary weights for bake TQ2 / fused kernels. Shared math in [`rlx-wake`](crates/rlx-wake/README.md) / [`rlx-wakeword-core`](crates/rlx-wakeword-core/README.md). WASM / Web Worker: [`rlx-wakeword-wasm`](crates/rlx-wakeword-wasm/README.md) (local `wasm-pack` only). Compat engines remain for parity.

| Crate | Notes |
|-------|-------|
| [`rlx-wakeword`](crates/rlx-wakeword/README.md) | Product session + train/pack |
| [`rlx-wakeword-core`](crates/rlx-wakeword-core/README.md) | `no_std` mel + CNN + ternary |
| [`rlx-wakeword-wasm`](crates/rlx-wakeword-wasm/README.md) | Node / browser / Web Worker (not on crates.io) |
| [`rlx-wake`](crates/rlx-wake/README.md) | Shared API / train CNN / ternary helpers |
| [`rlx-openwakeword`](crates/rlx-openwakeword/README.md) | Mel → embedding → phrase head |
| [`rlx-nanowakeword`](crates/rlx-nanowakeword/README.md) | Native CNN / lite |
| [`rlx-porcupine`](crates/rlx-porcupine/README.md) | Porcupine-style wake CNN |
| [`rlx-voxrt`](crates/rlx-voxrt/README.md) | VoxRT-style wake CNN |

```sh
just wakeword-train -- --synth --phrase hey_rlx --out-dir /tmp/wake_bundle --ternary
just features=all-backends wakeword-demo -- --wav clip.wav --bundle /tmp/wake_bundle --hop-ms 40 --device all
just wakeword-multi-bench
just wakeword-wasm-bench
just test-wakeword
just test-wakeword-backends
```

## Build and test

```sh
just check
just test
just build

cargo build -p rlx-models
cargo test  -p rlx-models
cargo test  -p rlx-models --features parity-pytorch
```

burnembed (`/Users/Shared/burnembed`) re-exports `rlx_models::embed` with `--features rlx`.

### Publishing (crates.io)

Prerequisite: upstream **`rlx*`** **0.2.20** published from the [RLX](https://github.com/MIT-RLX/rlx) repo. Verify registry resolution without a local patch:

```sh
rm -f .cargo/config.toml
cargo tree -p rlx-models-core -i rlx-runtime   # expect v0.2.20, no path source
```

Adding a model: [docs/adding-a-model.md](docs/adding-a-model.md) — identifying
the architecture, getting the tensor manifest from a header without downloading
weights, the test discipline, and the gates.

Pre-flight (same gates as `scripts/publish.sh` / `just lint` / CI):

```sh
just fmt-check
just lint                        # clippy + rustdoc, -D warnings, default features
just lint-features --changed     # the states `just lint` cannot see
cargo test --workspace --release --exclude kitten_tts_mini_rlx
```

`just lint` builds **default features only**, so code behind an optional
feature is compiled by nothing — the class of break where a field declared
`#[cfg(feature = "x")]` is read without the gate. `just lint-features` checks
each package's default features and its default + every optional extra; see
[AGENTS.md](AGENTS.md#verification).

Local auto-gate on commit: `just install-hooks` (sets `core.hooksPath=.githooks`). Cursor agents also rustfmt on edit and re-run the scoped gate on turn end.

Dry-run packaging (no upload):

```sh
just publish-list
just publish-dry-run
```

Real publish (tier order — `rlx-models-core` first, facade `rlx-models` last; needs `cargo login` or `CARGO_REGISTRY_TOKEN`):

```sh
./scripts/publish.sh --yes
```

See `scripts/publish.sh --help` for `--start-crate`, rate limits, and resume options.

### Real-weight integration tests

```sh
just fetch-real-weights              # downloads ~1.5 GB of small Q4_K_M GGUFs (idempotent)
just test-real-weights               # config + compat + chat-template across 4 families (~2 s/suite)
just test-real-weights-inference     # adds end-to-end forward inference (slow on CPU)
just test-net-hf                     # live HuggingFace Hub compat check (RLX_NET_TESTS=1)
```

Covers SmolLM2 135M (`llama`), Qwen 2.5 0.5B (`qwen2`), Gemma 3 270M (`gemma3` — currently `KnownUnimplemented(M2)`), and Llama 3.2 1B (`llama` + Llama-3 RoPE scaling). The inference path verifies the full `Llama32Runner`/`Qwen3Runner` packed-decode pipeline against real downloaded GGUFs.

### Auto-dispatch + compatibility check

```sh
rlx-run check <path-or-hf-repo>      # `SUPPORTED`, `KnownUnimplemented(<milestone>)`, `MissingMetadata`, or `Unknown`
rlx-run check <path> --json          # machine-readable verdict
rlx-run auto <weights> [args...]     # sniffs arch, dispatches to the right runner
```

Programmatic: [`rlx_models::run::check_path`](crates/rlx-cli/src/compat.rs), [`check_hf_repo`](crates/rlx-cli/src/compat.rs) (requires `compat-net` feature), [`auto_dispatch`](crates/rlx-cli/src/auto_dispatch.rs), [`ChatTemplate::from_gguf`](crates/rlx-cli/src/chat.rs). Implements the same load-time-field predicate llama.cpp uses (`general.architecture` + `<arch>.context_length` + `<arch>.embedding_length` + `<arch>.block_count` + `tokenizer.ggml.{model,tokens}`).

## Status

### Weights on Hugging Face (RLX packs)

Local staging lives under gitignored `weights/` (`vision/`, `lm/`, `tts/`, `asr/`, `audio/`). Each publishable directory maps to one Hub model under [`eugenehp`](https://huggingface.co/eugenehp).

| Hub primary | Examples |
|-------------|---------|
| Nested / outer **`.rlxp`** | `eugenehp/tiny-tts-rlx`, `soprano`, `moss-nano`, `rlx-tts`, `rlx-asr` |
| ONNX / safetensors / GGUF | Other TTS and vision redistribs (kokoro, chatterbox, bioclip, …) |

Native RLXP Hub repos ship **no** pack-time `.onnx`. Bake locally, then:

```bash
python3 scripts/prepare_weights_hf.py --cleanup          # cards / LICENSE / .gitattributes
python3 scripts/publish_weights_hf.py --dry-run          # list jobs
python3 scripts/publish_weights_hf.py --only moss-nano,soprano,tiny-tts-rlx,rlx-tts,rlx-asr
```

Asset helpers: [`rlx-assets`](crates/rlx-assets/README.md) (`native-pack` feature).

### Weights and parity

**rlx GGUF** = this repo can load `.gguf` through `GgufLoader` and the family runner. **GGUF on HF** = models on the Hub tagged `library:gguf` (counts are approximate; use the search link to browse).

| family | safetensors | rlx GGUF | GGUF on Hugging Face | parity |
|---|---|---|---|---|
| `bert`, `nomic`, `vision` (`embed`) | yes | yes (`bert`, `nomic-bert`, …) | **yes** — [minilm](https://huggingface.co/models?library=gguf&search=minilm) (~128), [bge](https://huggingface.co/models?library=gguf&search=bge) (~247), [nomic](https://huggingface.co/models?library=gguf&search=nomic) (~60); e.g. [nomic-embed-text-v1.5-GGUF](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF) (`nomic-bert`), [bge-small-en-v1.5-gguf](https://huggingface.co/CompendiumLabs/bge-small-en-v1.5-gguf). Vision embed: no GGUF sibling. | production (safetensors) |
| `dinov2` | yes | yes (`dinov2`; F32 drain or K-quant/Q4_0/Q8_0 packed `DequantMatMul` when quant tensors present) | **no** for `facebook/dinov2-*` — [dinov2](https://huggingface.co/models?library=gguf&search=dinov2) (0). Community converters (dinov2.cpp) use `dinov2` arch; tensor names must match HF keys. | production |
| `sam`, `sam2`, `sam3` | yes | yes (`sam` / `mobile-sam` / `sam2` F32 drain). **SAM3**: F32 drain or K-quant via fused CPU `gguf_matmul` (ViT, text, detector host+IR, seg cross-attn/mask/scoring, 1×1 inst/sem `DequantMatMul` IR); 3×3 pixel conv stays packed at load (one-time dequant cache on host, materialize for tier-1 IR compile) | **SAM1 ViT-H / SAM2**: no official Hub GGUF — [segment+anything](https://huggingface.co/models?library=gguf&search=segment+anything) (0), [sam2.1](https://huggingface.co/models?library=gguf&search=sam2.1) (0). **MobileSAM**: [mobilesam](https://huggingface.co/models?library=gguf&search=mobilesam) (2), e.g. [Acly/MobileSAM-GGUF](https://huggingface.co/Acly/MobileSAM-GGUF) (`mobile-sam`). **SAM3**: [sam3](https://huggingface.co/models?library=gguf&search=sam3) (1) — [rob-laz/sam3-gguf](https://huggingface.co/rob-laz/sam3-gguf) (`sam3`). Beware [TheBloke/SAM-GGUF](https://huggingface.co/TheBloke/SAM-GGUF) — 7B **chat LM** (`llama`), not Segment Anything. | production (encoder + mask path) |
| `qwen3` | yes | yes (Q4_K_M / Q5_K_M / Q6_K) | **yes** — [qwen3](https://huggingface.co/models?library=gguf&search=qwen3) (many); e.g. `unsloth/Qwen3-*-GGUF` | top-1 vs HF (with weights) |
| `qwen35` | — | yes | **yes** — same hub space; e.g. `Qwen/Qwen3.5-0.8B-Base`, `unsloth/Qwen3.5-0.8B-GGUF`, `unsloth/Qwen3.6-27B-MTP-GGUF`, `unsloth/Qwen3.8-27B-GGUF` (VLM: text GGUF + CLIP `mmproj-*.gguf`; hybrid gated-DeltaNet + periodic attention, MTP head; Q3_K_S text generation coherent on CPU/Metal, verified vs llama.cpp; `just fetch-qwen35-08b`, `just fetch-qwen36-27b`, `just fetch-qwen38-27b`). Qwen3.8-27B is the same `qwen35` arch as Qwen3.6-27B — identical metadata, 866-tensor layout and tokenizer; see [crates/rlx-qwen35/README.md](crates/rlx-qwen35/README.md#qwen38-27b). `Doses-AI/Pestle-27B-Ternary-GGUF` also loads here (`just fetch-pestle-27b`): Qwen3.6-27B with Pestle factorized ternary projections (`Q2_0` factor pairs + `G8_0` embed/lm_head + one dense BF16 block) — greedy-identical to the `mortar.cpp` reference on Metal; both schemes + the factorized graph verified on **all 7** backends | coherent vs llama.cpp (`QWEN35_GGUF_PATH` / `parity-llama`) |
| `qwen4exp` | yes | yes (packed projections and expert banks; host-gathered PLE) | **yes** — e.g. [`unsloth/Qwen3.8-Flash-Next-GGUF`](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF), [`ggml-org/Qwen3.8-Flash-Next-GGUF`](https://huggingface.co/ggml-org/Qwen3.8-Flash-Next-GGUF) (`general.architecture = qwen4exp`; the 51 B-parameter `per_layer_token_embd` n-gram table is gathered host-side, never a graph param) | both block kinds **and decode-vs-prefill** on published weights via a 186 MB range-sliced subset (`just qwen4exp-real`); tensor manifest + orientations checked against the real 1224-tensor list for all 48 blocks; prefill / chunked prefill / decode / MTP / native ViT all run (the tower on 3 real mmproj blocks, and element-for-element against `rlx-qwen35`'s independent implementation); no end-to-end generation on the full 48-layer checkpoint. **Qwen4-35B-A3B** ([`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), [`oracomputing/Qwen4-35B-A3B-Ora-GGUF`](https://huggingface.co/oracomputing/Qwen4-35B-A3B-Ora-GGUF) 2.6/3.5bpw): whole-model logits vs transformers `qwen4_moe` ≤1.7e-5 on Metal and CPU (`just test-qwen4-parity`) |
| `llama32` | yes | yes | **yes** — [llama-3.2](https://huggingface.co/models?library=gguf&search=llama-3.2) (~5k) | vs llama.cpp when `LLAMA32_GGUF_PATH` |
| `minicpm5` | yes | yes (`llama`) | **yes** — [MiniCPM5-1B-GGUF](https://huggingface.co/openbmb/MiniCPM5-1B-GGUF) (Q4_K_M / Q8_0 / F16) | vs PyTorch (`minicpm5_parity`); `rlx-minicpm5` 0.2.6 on `rlx-llama32` 0.2.6; GGUF packed CPU/Metal |
| `tinyllama` | yes | yes (`llama`) | **yes** — [TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF](https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF) (Q4_K_M / Q8_0 / Q6_K) | real-weight GGUF packed prefill vs CPU (`tinyllama_backend_gguf_check`); wraps `rlx-llama32` |
| `carbon` | yes | yes (`llama`) | **yes** — [HuggingFaceBio/Carbon-500M](https://huggingface.co/HuggingFaceBio/Carbon-500M) safetensors (bf16); larger Carbon 3B/8B share the tokenizer | DNA LM: stock `model_type = llama` routes to `llama32`; native hybrid Qwen3-BPE + DNA-6mer tokenizer (`rlx-carbon`) |
| `lfm` | — | yes (`lfm2`) | **yes** — [LiquidAI/LFM2.5-2.6B-GGUF](https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF) (BF16 / F16 / Q4_0 / Q4_K_M / Q5_K_M / Q6_K / Q8_0) | hybrid ShortConv + GQA-attention (`Lfm2GgufRunner`, packed `DequantMatMul`); **token-identical greedy CPU/Metal/MLX/CUDA** (1.2B-Q4_K_M decode ~97 Metal / ~35 CUDA / ~31 CPU tok/s) + wgpu / Vulkan / WebGL2 (native) |
| `llada2` | yes | — | **preview** — [llada2](https://huggingface.co/models?library=gguf&search=llada2) (1): [LLaDA2.0-mini-preview-GGUF](https://huggingface.co/wsbagnsv1/LLaDA2.0-mini-preview-GGUF) (`llada2`) | vs PyTorch when `LLADA2_MODEL_DIR` |
| `flux2` | yes (BFL / NVFP4 safetensors) | yes (denoiser `.gguf`, `architecture: flux`; K-quant GGUF uses packed `DequantMatMul`; `Flux2Runner` + VAE/TE safetensors) | **yes** — [flux2](https://huggingface.co/models?library=gguf&search=flux2) (~53); e.g. [unsloth/FLUX.2-klein-9B-GGUF](https://huggingface.co/unsloth/FLUX.2-klein-9B-GGUF), [city96/FLUX.2-dev-gguf](https://huggingface.co/city96/FLUX.2-dev-gguf) | GGUF = denoiser only; VAE + Qwen3 TE still safetensors dirs |
| `vjepa2` | yes | yes (`vjepa2` / `vjepa`, F32 drain) | **no** Hub GGUF yet — [vjepa](https://huggingface.co/models?library=gguf&search=vjepa) (0) | synthetic + optional weight checks |
| `wav2vec2-bert` | yes | yes (`w2v-bert` / `wav2vec2`, F32 drain) | **no** for Seamless W2V-BERT — [w2v-bert](https://huggingface.co/models?library=gguf&search=w2v-bert) (0). Classic ASR: [wav2vec2](https://huggingface.co/models?library=gguf&search=wav2vec2) (~7), e.g. `cstr/wav2vec2-*-GGUF` (`wav2vec2` arch; keys may not match W2V-BERT) | vs HF when `RLX_W2V_BERT_DIR` + python reference |

To discover GGUF on the Hub: open [Models → library GGUF](https://huggingface.co/models?library=gguf) and add a **search term** matching the family (`qwen3`, `bge`, `flux2`, …). Check the model card **Architecture** field — many repos share a name but are unrelated LMs.

### Backends

Every model family targets the same standard backends: **CPU, Metal, MLX, CUDA, ROCm, WGPU (`gpu`), Vulkan**. SAM also accepts **`tpu`**. Policy lives in [`rlx_core::device_capabilities`](crates/rlx-models-core/src/device_capabilities.rs); runners call `validate_standard_device` (or `validate_sam_device`) at build time.

Enable GPU at compile time with matching features on `rlx-models` or any model crate, e.g. `cargo build -p rlx-qwen3 --features all-backends` or `cargo run -p rlx-models --features metal --bin rlx-run -- qwen3 …`. Per-crate binaries (`rlx-qwen3`, `rlx-sam3`, …) expose the same feature names. CLI: `cpu`, `metal`/`mps`, `mlx`, `cuda`, `rocm`/`hip`, `gpu`/`wgpu`, `vulkan`.

Legend: ✅ supported · ⚠️ partial (host fallback or open runtime gap) · ❌ not supported

| family | cpu | metal | mlx | cuda | rocm | wgpu | vulkan | notes |
|---|---|---|---|---|---|---|---|---|
| `embed` (`bert`, `nomic`, `vision`) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | [`RlxEmbed::from_dir_on`](crates/rlx-embed/src/runtime.rs); `from_dir` defaults to CPU |
| `dinov2` | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | [`DinoV2Runner`](crates/rlx-dinov2/src/runner.rs) `--device` |
| `uni2` | ✅ | ✅ | ✅ | ⚠️ | ⚠️ | ✅ | ⚠️ | [`Uni2Runner`](crates/rlx-uni2/src/runner.rs) `--device`; **CPU/Metal/MLX/wgpu bit-exact vs timm (cosine 1.0)**; wgpu correct via auto no-reuse workaround (open rlx-wgpu executor reuse bug); CUDA/ROCm/Vulkan untested (no local hw) |
| `bioclip2` | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | [`BioClip2Runner`](crates/rlx-bioclip2/src/runner.rs) `--device`; 100% open_clip parity verified on cpu/metal/mlx/wgpu |
| `openclip` | ✅ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | [`OpenClipVision`](crates/rlx-openclip/src/runner.rs) `--device`; `transformers` parity on cpu, other backends untested |
| `sam`, `sam2`, `sam3` | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | SAM v1 also accepts `tpu`; CPU/Metal/MLX most exercised in CI |
| `qwen3` | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | packed GGUF: CPU + Metal native; MLX/wgpu/CUDA prefill via CPU path (`rlx_core::packed_gguf_*`); MTP decode not wired |
| `qwen35` | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | `--device` on all backends; some ops use host GDN/dequant on GPU; MoE offload may keep experts on host. Qwen3.5-0.8B (HF) is token-identical to transformers on wgpu (active-extent prefill is off there: wgpu shrinks every step, which zeroed half the exported GDN state) and on `--device opengl` — the WebGL2 planner, run natively; GatedDeltaNet unrolls on backends without it, carrying the final state out. In the browser (WebGPU) via `rlx-models-web`'s `Qwen35Generator` from a Q4_K_M or BF16 GGUF kept packed — `just fetch-qwen35-web` |
| `llama32` | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | `rlx-llama32` 0.2.6: Metal decode guard + packed GGUF helpers; same packed rules as Qwen3 |
| `minicpm5` | ✅ | ✅ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | ⚠️ | Wraps `rlx-llama32`; safetensors decode on CPU/Metal; GGUF `--packed` parity on CPU/Metal (MLX/wgpu tests use CPU prefill path) |
| `tinyllama` | ✅ | ✅ | ✅ | ⚠️ | — | ⚠️ | — | Wraps `rlx-llama32`; GGUF `--packed` parity CPU/Metal/MLX; CUDA prefill on CPU; wgpu buffer limits on some GPUs |
| `carbon` | ✅ | ✅ | ✅ | ⚠️ | ⚠️ | ✅ | ⚠️ | DNA LM wrapping `rlx-llama32`; **byte-identical greedy DNA continuation verified on CPU/Metal/MLX/wgpu + CoreML (ANE)**; CUDA/ROCm/Vulkan inherited from `rlx-llama32` (no local hw). `--features macos-gpu`; example `dna_generate` |
| `lfm` | ✅ | ✅ | ✅¹ | ✅ | ⚠️² | ✅³ | ✅³ | LFM2 / LFM2.5 hybrid ShortConv + attention (`Lfm2GgufRunner`, **packed** GGUF `DequantMatMul`). **Token-identical greedy across CPU/Metal/MLX/CUDA.** Decode on LFM2.5-1.2B-Q4_K_M: **~97 Metal · ~35 CUDA** (→~39 `RLX_CUDA_Q4K_GEMV_COOP=1`) **· ~31 CPU** (int8 fast path default) **· ~5 MLX** tok/s. CUDA validated on RTX 3080 Ti — **~2×** from computing the tied lm_head as `embed @ hiddenᵀ` (transpose the tiny activation, not the ~512 MB embedding) + stride-based rank-3 seq-major attention (both bit-exact; `RLX_CUDA_ATTN_RANK4=1` reverts). ¹MLX coherent but slow: Q4_K has no on-device fused kernel so it dequants to f32 (use Metal on macOS). ²ROCm: `rlx-rocm` builds, but ROCm 7 dropped MI100/gfx908 (no HSA agent). ³wgpu/Vulkan run natively (the old host-CPU fallback is gone; `RLX_PACKED_GGUF_{WGPU,VULKAN}_HOST=1` forces it), and in the browser via `rlx-models-web` (WebGPU, WebGL2). Example `lfm2_generate` |
| `llada2` | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | MoE predictive expert offload on all standard backends (GPU uses resident experts + host fallback) |
| `flux2` | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | Full pipeline; text encoder compiled on Metal/MLX by default, host once on CUDA/ROCm/WGPU/Vulkan |
| `vjepa2` | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | Runner `--device` |
| `wav2vec2-bert` | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | [`Wav2Vec2BertRunner`](crates/rlx-wav2vec2-bert/src/runner.rs) `--device` |

Multi-tenant serving (paged KV, continuous batching) lives in `rlx_runtime::paged_kv`; `qwen3::generator` is single-stream.

## Gotchas

- Safetensors names ≠ IR `Param` names — `weight_map.rs` renames; GGUF uses `GgufLoader`.
- **GGUF LMs** (`qwen3`, `qwen35`, `llama32`, `minicpm5`, `tinyllama`): pass a `.gguf` file or a directory with one `.gguf` / `model.safetensors`. Wrong-family files get a redirect (`rlx_core::assert_gguf_family`). Shared helpers: `resolve_weights_file`, `WeightFormat::resolve`, `open_loader_resolved`. MiniCPM5 and TinyLlama expect `general.architecture = llama` and HF `model_type = llama`; TinyLlama also checks 2048×22 dims.
- **Packed GGUF prefill** (`--packed`, K-quant): use `rlx_core::{packed_gguf_compile_guard, compile_options_for_packed_gguf_prefill_with_profile, packed_gguf_execution_device}` in `rlx-llama32`, `rlx-qwen3`, `rlx-gemma`, and `rlx-minicpm5`. Metal sets `RLX_DISABLE_MPSGRAPH=1` during compile; MLX uses `RLX_MLX_MODE=lazy` (host GGUF dequant); wgpu/CUDA/ROCm disable fusion and may run prefill on CPU until upstream GPU parity.
- **GGUF elsewhere on HF** (embed, FLUX, SAM3, …) does not imply rlx support — see [Weights and parity](#weights-and-parity) column *GGUF on Hugging Face*.
- **GGUF shapes** are innermost-first labels; byte layout matches safetensors row-major — do not transpose in `take`.
- Unsupported GGUF quants (Q1_0, Q2_K, IQ*, …) error cleanly.
- **27B GGUF on Mac**: F32 dequant ≈ 108 GB; needs Metal `Op::DequantMatMul` to stay packed (~13.5 GB).
- Pooling in `embed::pooling`.
- **SentencePiece**: use `rlx_core::sentencepiece`, not the `sentencepiece` crate. That crate builds C++ and statically links its own protobuf, which corrupts ONNX Runtime's model parsing ("Protobuf parsing failed") in any binary that also links `ort`.
- New arch: new crate under `crates/`, facade hook, optional parity test.

## Per-crate READMEs

Model-specific runbooks live next to each crate. Agent quick reference: [AGENTS.md](AGENTS.md).

| Crate | README |
|-------|--------|
| `rlx-jlens` | [crates/rlx-jlens/README.md](crates/rlx-jlens/README.md) |
| `rlx-deepdream` | [crates/rlx-deepdream/README.md](crates/rlx-deepdream/README.md) |
| `rlx-deepdream-web` | [crates/rlx-deepdream-web/README.md](crates/rlx-deepdream-web/README.md) |
| `rlx-fgd` | [crates/rlx-fgd/README.md](crates/rlx-fgd/README.md) |
| `rlx-svreg` | [crates/rlx-svreg/README.md](crates/rlx-svreg/README.md) |
| `rlx-tune` | [crates/rlx-tune/README.md](crates/rlx-tune/README.md) |
| `rlx-fft` | [crates/rlx-fft/README.md](crates/rlx-fft/README.md) |
| `rlx-qwen3-tts` | [crates/rlx-qwen3-tts/README.md](crates/rlx-qwen3-tts/README.md) |
| `rlx-kittentts` | [crates/rlx-kittentts/README.md](crates/rlx-kittentts/README.md) |
| `rlx-tts` | [crates/rlx-tts/README.md](crates/rlx-tts/README.md) |
| `rlx-orpheus` | [crates/rlx-orpheus/README.md](crates/rlx-orpheus/README.md) |
| `rlx-kyutai-tts` | [crates/rlx-kyutai-tts/README.md](crates/rlx-kyutai-tts/README.md) |
| `rlx-pocket-tts` | [crates/rlx-pocket-tts/README.md](crates/rlx-pocket-tts/README.md) |
| `rlx-inflect-nano` | [crates/rlx-inflect-nano/README.md](crates/rlx-inflect-nano/README.md) |
| `rlx-sanotts` | [crates/rlx-sanotts/README.md](crates/rlx-sanotts/README.md) |
| `rlx-tada` | [crates/rlx-tada/README.md](crates/rlx-tada/README.md) |
| `rlx-fish` | [crates/rlx-fish/README.md](crates/rlx-fish/README.md) |
| `rlx-glm5next` | [crates/rlx-glm5next/README.md](crates/rlx-glm5next/README.md) |
| `rlx-mistral-large4` | [crates/rlx-mistral-large4/README.md](crates/rlx-mistral-large4/README.md) |
| `rlx-qwen4exp` | [crates/rlx-qwen4exp/README.md](crates/rlx-qwen4exp/README.md) |
| `rlx-timesfm3` | [crates/rlx-timesfm3/README.md](crates/rlx-timesfm3/README.md) |
| `rlx-timestral` | [crates/rlx-timestral/README.md](crates/rlx-timestral/README.md) |
| `rlx-denoise` | [crates/rlx-denoise/README.md](crates/rlx-denoise/README.md) |
| `rlx-nllb` | [crates/rlx-nllb/README.md](crates/rlx-nllb/README.md) |
| `rlx-translate` | [crates/rlx-translate/README.md](crates/rlx-translate/README.md) |
| `rlx-translategemma` | [crates/rlx-translategemma/README.md](crates/rlx-translategemma/README.md) |
| `rlx-hy-mt` | [crates/rlx-hy-mt/README.md](crates/rlx-hy-mt/README.md) |
| `rlx-fireredaudio` | [crates/rlx-fireredaudio/README.md](crates/rlx-fireredaudio/README.md) |
| `rlx-f0` | [crates/rlx-f0/README.md](crates/rlx-f0/README.md) |
| `rlx-voice-gender` | [crates/rlx-voice-gender/README.md](crates/rlx-voice-gender/README.md) |
| `rlx-conformer-ctc-core` | [crates/rlx-conformer-ctc-core/README.md](crates/rlx-conformer-ctc-core/README.md) |
| `rlx-voice-link` | [crates/rlx-voice-link/README.md](crates/rlx-voice-link/README.md) |
| `rlx-ten-vad-core` | [crates/rlx-ten-vad-core/README.md](crates/rlx-ten-vad-core/README.md) |
| `rlx-ten-vad-fpga` | [crates/rlx-ten-vad-fpga/README.md](crates/rlx-ten-vad-fpga/README.md) |
| `rlx-ten-vad-mcu` | [crates/rlx-ten-vad-mcu/README.md](crates/rlx-ten-vad-mcu/README.md) |
| `kitten_tts_mini_rlx` | [crates/kitten_tts_mini_rlx/README.md](crates/kitten_tts_mini_rlx/README.md) |
| `rlx-gemma` | [crates/rlx-gemma/README.md](crates/rlx-gemma/README.md) |
| `rlx-minicpm5` | [crates/rlx-minicpm5/README.md](crates/rlx-minicpm5/README.md) |
| `rlx-tinyllama` | [crates/rlx-tinyllama/README.md](crates/rlx-tinyllama/README.md) |
| `rlx-s1` | [crates/rlx-s1/README.md](crates/rlx-s1/README.md) |
| `rlx-llama32` | [crates/rlx-llama32/README.md](crates/rlx-llama32/README.md) |
| `rlx-locateanything` | [crates/rlx-locateanything/README.md](crates/rlx-locateanything/README.md) |
| `rlx-fara` | [crates/rlx-fara/README.md](crates/rlx-fara/README.md) |
| `rlx-ppocrv6` | [crates/rlx-ppocrv6/README.md](crates/rlx-ppocrv6/README.md) |
| `rlx-trellis2` | [crates/rlx-trellis2/README.md](crates/rlx-trellis2/README.md) |
| `rlx-minimax-h3` | [crates/rlx-minimax-h3/README.md](crates/rlx-minimax-h3/README.md) |
| `rlx-vad` | [crates/rlx-vad/README.md](crates/rlx-vad/README.md) |
| `rlx-ten-vad` | [crates/rlx-ten-vad/README.md](crates/rlx-ten-vad/README.md) |
| `rlx-wake` | [crates/rlx-wake/README.md](crates/rlx-wake/README.md) |
| `rlx-wakeword-core` | [crates/rlx-wakeword-core/README.md](crates/rlx-wakeword-core/README.md) |
| `rlx-wakeword` | [crates/rlx-wakeword/README.md](crates/rlx-wakeword/README.md) |
| `rlx-wakeword-wasm` | [crates/rlx-wakeword-wasm/README.md](crates/rlx-wakeword-wasm/README.md) |
| `rlx-openwakeword` | [crates/rlx-openwakeword/README.md](crates/rlx-openwakeword/README.md) |
| `rlx-nanowakeword` | [crates/rlx-nanowakeword/README.md](crates/rlx-nanowakeword/README.md) |
| `rlx-porcupine` | [crates/rlx-porcupine/README.md](crates/rlx-porcupine/README.md) |
| `rlx-voxrt` | [crates/rlx-voxrt/README.md](crates/rlx-voxrt/README.md) |
| `rlx-mamba` | [crates/rlx-mamba/README.md](crates/rlx-mamba/README.md) |
| `rlx-ssm` | [crates/rlx-ssm/README.md](crates/rlx-ssm/README.md) |
| `rlx-models-core` (`rlx-core`) | [crates/rlx-models-core/README.md](crates/rlx-models-core/README.md) |
| `rlx-clinicalbert` | [crates/rlx-clinicalbert/README.md](crates/rlx-clinicalbert/README.md) |
| `rlx-onnx-import` | [`rlx` repo: crates/io/rlx-onnx-import](https://github.com/MIT-RLX/rlx/tree/main/crates/io/rlx-onnx-import) |
| `rlx-onnx-decompose` | [crates/rlx-onnx-decompose/README.md](crates/rlx-onnx-decompose/README.md) |
| Voxtral TTS training | [docker/voxtral-tts/README.md](docker/voxtral-tts/README.md) |

Crates without a dedicated README are documented in [What's here](#whats-here) and the facade examples under `crates/rlx-models/examples/`.

## License

GPL-3.0-only.
