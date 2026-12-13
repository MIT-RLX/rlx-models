#!/usr/bin/env python3
"""Reference for rlx-odesa: a tiny random odesa-1-pro checkpoint and what it computes.

odesa-1-pro (`sovereignai_transcribe`) is a Whisper-large-v3 encoder, a two-layer
projector (4 encoder frames → one LM row, gelu, no biases) and Gemma-4-26B-A4B.
This script never imports the checkpoint's own modeling code: the encoder, the LM
and the feature extractor are transformers' `WhisperEncoder`, `Gemma4TextModel` and
`WhisperFeatureExtractor`; the projector and the audio splice are transcribed here.

The tiny model keeps every structural switch of the real configs (it starts from
odesa's `config.json` and shrinks the sizes): MoE blocks, `attention_k_eq_v`,
global head dim, proportional partial RoPE on full layers, sliding layers,
final-logit softcap, 128 mel bins, 1500 encoder positions.

    python scripts/odesa_reference.py --config ODESA/config.json --out DIR

writes DIR/model/{config.json, model.safetensors}, DIR/audio.f32 (35 s of 16 kHz
PCM: two windows) and DIR/reference.json: prompt ids, the projected audio rows,
and greedy tokens with each step's logits and top-1/top-2 margin.
"""

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import Gemma4TextConfig, Gemma4TextModel, WhisperConfig, WhisperFeatureExtractor
from transformers.models.whisper.modeling_whisper import WhisperEncoder

WINDOW = 480_000  # 30 s at 16 kHz
FRAMES = 3000  # mel frames per window
DOWNSAMPLE = 4


def tiny_configs(real):
    text = copy.deepcopy(real["text_config"])
    text.update(
        hidden_size=48,
        intermediate_size=40,
        moe_intermediate_size=12,
        num_experts=6,
        top_k_experts=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_global_key_value_heads=1,
        head_dim=16,
        global_head_dim=32,
        num_hidden_layers=6,
        layer_types=["sliding_attention"] * 5 + ["full_attention"],
        sliding_window=128,
        vocab_size=512,
        vocab_size_per_layer_input=512,
        dtype="float32",
    )
    audio = copy.deepcopy(real["audio_config"])
    audio.update(
        d_model=64,
        encoder_layers=2,
        encoder_attention_heads=4,
        encoder_ffn_dim=256,
        decoder_layers=1,
        decoder_attention_heads=4,
        decoder_ffn_dim=256,
        dtype="float32",
    )
    top = {k: v for k, v in real.items() if k not in ("text_config", "audio_config", "auto_map")}
    top.update(audio_token_id=300, bos_token_id=2, eos_token_id=1, pad_token_id=0, dtype="float32")
    return top, text, audio


def log_mel(fe, pcm):
    """`SovereignAITranscribeProcessor._process_audio`: whole windows, one normalization."""
    n = max(1, math.ceil(len(pcm) / WINDOW))
    mel = fe(
        [pcm],
        sampling_rate=16000,
        padding="max_length",
        max_length=n * WINDOW,
        truncation=False,
        return_attention_mask=False,
        return_tensors="pt",
    )["input_features"][0]
    return mel.reshape(mel.shape[0], n, -1).transpose(0, 1).contiguous(), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="odesa-1-pro config.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--new-tokens", type=int, default=12)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=JSON",
                    help="override a tiny text_config field, e.g. enable_moe_block=false")
    args = ap.parse_args()
    torch.manual_seed(0)
    out = Path(args.out)
    (out / "model").mkdir(parents=True, exist_ok=True)

    real = json.loads(Path(args.config).read_text())
    top, text_d, audio_d = tiny_configs(real)
    for kv in args.set:
        k, v = kv.split("=", 1)
        text_d[k] = json.loads(v)
    tcfg = Gemma4TextConfig(**{k: v for k, v in text_d.items() if k != "model_type"})
    acfg = WhisperConfig(**{k: v for k, v in audio_d.items() if k != "model_type"})

    lm = Gemma4TextModel(tcfg).eval()
    enc = WhisperEncoder(acfg).eval()
    h, d = tcfg.hidden_size, acfg.d_model
    lin1 = torch.randn(h, d * DOWNSAMPLE) * (d * DOWNSAMPLE) ** -0.5
    lin2 = torch.randn(h, h) * h**-0.5
    with torch.no_grad():
        # Random gains away from 1, so a missed `w - 1` or a wrong norm shows.
        for name, p in lm.named_parameters():
            if name.endswith("norm.weight") or "layernorm" in name:
                p.copy_(1.0 + 0.3 * torch.randn_like(p))
            elif name.endswith("router.scale") or name.endswith("per_expert_scale"):
                p.copy_(1.0 + 0.3 * torch.randn_like(p))
        for name, b in lm.named_buffers():
            if name.endswith("layer_scalar"):
                b.copy_(0.5 + torch.rand_like(b))
        for p in enc.parameters():
            if p.dim() == 1:
                p.add_(0.1 * torch.randn_like(p))

    tensors = {}
    for k, v in enc.state_dict().items():
        tensors[f"model.audio_tower.{k}"] = v
    for k, v in lm.state_dict().items():
        tensors[f"model.language_model.{k}"] = v
    tensors["model.embed_audio.linear_1.weight"] = lin1
    tensors["model.embed_audio.linear_2.weight"] = lin2
    save_file({k: v.contiguous().float() for k, v in tensors.items()}, out / "model" / "model.safetensors")
    config = dict(top, text_config=text_d, audio_config=audio_d)
    (out / "model" / "config.json").write_text(json.dumps(config, indent=1))

    # 35 s: two windows, the second mostly padding.
    t = np.arange(35 * 16000) / 16000.0
    rng = np.random.default_rng(0)
    pcm = (0.3 * np.sin(2 * np.pi * (220 + 40 * t) * t) * (1 + np.sin(2 * np.pi * 0.7 * t))
           + 0.02 * rng.standard_normal(t.shape)).astype(np.float32)
    pcm.tofile(out / "audio.f32")

    fe = WhisperFeatureExtractor(feature_size=acfg.num_mel_bins, sampling_rate=16000, hop_length=160,
                                 chunk_length=30, n_fft=400, padding_value=0.0, dither=0.0)
    mel, n_windows = log_mel(fe, pcm)
    with torch.no_grad():
        frames = enc(mel).last_hidden_state  # [n, 1500, d]
        rows = frames.reshape(-1, d * DOWNSAMPLE)
        audio = (torch.nn.functional.gelu(rows @ lin1.T)) @ lin2.T  # [n*375, h]

    n_audio = n_windows * FRAMES // 2 // DOWNSAMPLE
    prefix, suffix = [2, 10, 11, 12, 13, 301], [302, 14, 15, 16]
    ids = prefix + [top["audio_token_id"]] * n_audio + suffix

    with torch.no_grad():
        greedy, margins, step_logits = [], [], []
        cur = list(ids)
        for _ in range(args.new_tokens):
            x = torch.tensor([cur])
            emb = lm.embed_tokens(x)  # scaled by sqrt(hidden)
            mask = (x == top["audio_token_id"]).unsqueeze(-1).expand_as(emb)
            emb = emb.masked_scatter(mask, audio)
            hid = lm(inputs_embeds=emb).last_hidden_state[0, -1]
            logits = hid @ lm.embed_tokens.weight.T
            cap = tcfg.final_logit_softcapping
            logits = torch.tanh(logits / cap) * cap
            step_logits.append(logits.tolist())
            top2 = torch.topk(logits, 2)
            greedy.append(int(top2.indices[0]))
            margins.append(float(top2.values[0] - top2.values[1]))
            cur.append(greedy[-1])

    ref = {
        "prompt_ids": ids,
        "n_windows": n_windows,
        "audio_rows": audio.tolist(),
        "mel_first_window_head": mel[0, :, :8].tolist(),
        "greedy": greedy,
        "margins": margins,
        "logits": step_logits,
    }
    (out / "reference.json").write_text(json.dumps(ref))
    print(f"{n_windows} windows, {n_audio} audio rows, greedy {greedy}, min margin {min(margins):.3f}")


if __name__ == "__main__":
    main()
