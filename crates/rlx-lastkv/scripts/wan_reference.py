#!/usr/bin/env python3
"""Reference outputs from the LastKV PyTorch video code (`lastkv.videogen`), in f32.

  wan_reference.py tiny OUT_DIR
      A random 3-layer `AKV2541ReuseKVCausalWanModel` (fixture for
      `tests/video_parity.rs`): weights, noise, prompt encodings and the
      `generate_latents` result for 9 latent frames (3 blocks), with
      `force_first_local_kv_tokens` splitting a frame. Also a random small
      UMT5 encoder and a random small VAE decoder with their outputs.

  wan_reference.py rollout64 BASE_DIR OUT_DIR
      `generate_latents` again in float64 on the `real` run's inputs (noise and
      prompt encodings): the f32 rounding floor both f32 runs are judged by.

  wan_reference.py real BASE_DIR OUT_DIR [--size HxW] [--frames N] [--steps S]
      The public Wan2.1-T2V-1.3B weights in the LastKV architecture (the
      LastKV-Wan generator weights are not published): UMT5 on the prompt,
      `generate_latents`, and the VAE decode, stage by stage, each stage's
      inputs and outputs written for `examples/wan_check.rs`.

Every stage is called through the reference's own modules; only the input
plumbing (fixed noise, prompt ids) is here.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from lastkv.videogen.model import AKV2541ReuseKVCausalWanModel
from lastkv.videogen.pipeline import LastKVWanPipeline, VAE_MEAN, VAE_STD, DEFAULT_NEGATIVE_PROMPT
from lastkv.videogen.layers import rope_params


def f32(path, t):
    t.detach().to(torch.float32).contiguous().numpy().astype("<f4").tofile(path)


def tiny_dit_config():
    return dict(model_type="t2v", patch_size=[1, 2, 2], dim=16, ffn_dim=32,
                num_heads=2, num_layers=3, text_dim=8, text_len=5, freq_dim=16,
                in_dim=2, out_dim=2, qk_norm=True, cross_attn_norm=True,
                akv_mode="reusekv", v_gap=95, num_frame_per_block=3,
                force_first_local_kv_tokens=3, eps=1e-6)


def tiny(out):
    torch.manual_seed(123)
    cfg = tiny_dit_config()
    model = AKV2541ReuseKVCausalWanModel(**cfg).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("bias") or "modulation" in name:
                p.normal_(std=0.3)
        model.head.head.weight.normal_(std=0.3)
        model.prev_block_alphas.normal_()
    (out / "tiny_dit_config.json").write_text(json.dumps(dict(cfg, _class_name=type(model).__name__)))
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, out / "tiny_dit.safetensors")
    pipe = LastKVWanPipeline(model, device="cpu", dtype=torch.float32)
    noise = torch.randn(1, 9, 2, 4, 4)
    positive, negative = torch.randn(4, 8), torch.randn(3, 8)
    for steps in (1, 3):
        lat = pipe.generate_latents(noise, [positive], [negative], steps=steps, progress=False)
        f32(out / f"tiny_dit_latents_s{steps}.f32", lat[0])
    f32(out / "tiny_dit_noise.f32", noise[0])
    f32(out / "tiny_dit_positive.f32", positive)
    f32(out / "tiny_dit_negative.f32", negative)
    print("dit", tuple(lat.shape), float(lat.abs().mean()))
    tiny_t5(out)
    tiny_vae(out)


def tiny_t5(out):
    from lastkv.videogen.t5 import T5Encoder
    torch.manual_seed(5)
    enc = T5Encoder(vocab=40, dim=32, dim_attn=32, dim_ffn=48, num_heads=4, num_layers=2,
                    num_buckets=32, shared_pos=False, dropout=0.0).eval()
    with torch.no_grad():
        for name, p in enc.named_parameters():
            if "norm" in name:
                p.normal_(mean=1.0, std=0.2)
    ids = torch.tensor([[5, 17, 3, 22, 9, 1, 0, 0, 0, 0, 0, 0]])
    mask = (ids != 0).long()
    mask[0, 5] = 1  # an explicit end token (id 1) is part of the sequence
    with torch.no_grad():
        y = enc(ids, mask)
    save_file({k: v.contiguous() for k, v in enc.state_dict().items()}, out / "tiny_t5.safetensors")
    json.dump({"ids": ids[0].tolist(), "len": int(mask.sum())}, open(out / "tiny_t5_ids.json", "w"))
    f32(out / "tiny_t5_out.f32", y[0, : int(mask.sum())])
    rel = torch.arange(-600, 601)[None]
    buckets = enc.blocks[0].pos_embedding._relative_position_bucket(rel)[0]
    json.dump(buckets.tolist(), open(out / "umt5_buckets_pm600.json", "w"))
    print("t5", tuple(y.shape))


def tiny_vae(out):
    from lastkv.videogen.vae import WanVAE_
    torch.manual_seed(7)
    vae = WanVAE_(dim=4, z_dim=4, dim_mult=[1, 2, 4, 4], num_res_blocks=2, attn_scales=[],
                  temperal_downsample=[False, True, True], dropout=0.0).eval()
    with torch.no_grad():
        for name, p in vae.named_parameters():
            if "decoder" in name or name.startswith("conv2"):
                if name.endswith("gamma"):
                    p.normal_(mean=1.0, std=0.2)
                elif name.endswith("bias"):
                    p.normal_(std=0.1)
                else:
                    fan = p[0].numel()
                    p.normal_(std=1.0 / math.sqrt(fan))
    state = {k: v.contiguous() for k, v in vae.state_dict().items()
             if k.startswith("decoder.") or k.startswith("conv2.")}
    save_file(state, out / "tiny_vae.safetensors")
    z = torch.randn(1, 4, 3, 4, 6)
    mean, inv_std = torch.randn(4) * 0.3, 1.0 / (1.0 + torch.rand(4))
    with torch.no_grad():
        video = vae.decode(z, [mean, inv_std])
    f32(out / "tiny_vae_z.f32", z[0])
    f32(out / "tiny_vae_scale.f32", torch.cat([mean, inv_std]))
    f32(out / "tiny_vae_video.f32", video[0])
    print("vae", tuple(video.shape))


def real(base, out, height, width, frames, steps, prompt):
    from lastkv.videogen.t5 import T5EncoderModel
    from lastkv.videogen.vae import _video_vae
    from lastkv.videogen.pipeline import latent_frame_count
    torch.set_grad_enabled(False)
    stage = out.name
    # 1. UMT5 on the prompt pair, block by block in f32 over the bf16 weights.
    enc = T5EncoderModel.__new__(T5EncoderModel)
    from lastkv.videogen.tokenizers import HuggingfaceTokenizer
    tok = HuggingfaceTokenizer(name=str(base / "google/umt5-xxl"), seq_len=512, clean="whitespace")
    ids, mask = tok([prompt, DEFAULT_NEGATIVE_PROMPT], return_mask=True, add_special_tokens=True)
    json.dump({"prompt": prompt, "negative": DEFAULT_NEGATIVE_PROMPT,
               "ids": ids.tolist(), "lens": mask.sum(1).tolist()}, open(out / "real_ids.json", "w"))
    contexts = umt5_streamed(base / "models_t5_umt5-xxl-enc-bf16.pth", ids, mask)
    for i, c in enumerate(contexts):
        f32(out / f"real_context{i}.f32", c)
    print("t5", [tuple(c.shape) for c in contexts], flush=True)

    # 2. The rollout with the base Wan weights and fixed per-head alphas.
    model = load_base_dit(base)
    latent_frames = latent_frame_count(frames, model.num_frame_per_block)
    g = torch.Generator().manual_seed(42)
    noise = torch.randn((1, latent_frames, 16, height // 8, width // 8), generator=g)
    f32(out / "real_noise.f32", noise[0])
    pipe = LastKVWanPipeline(model, device="cpu", dtype=torch.float32)
    lat = pipe.generate_latents(noise, [contexts[0]], [contexts[1]], steps=steps, progress=True)
    f32(out / "real_latents.f32", lat[0])
    json.dump({"height": height, "width": width, "frames": frames, "latent_frames": latent_frames,
               "steps": steps}, open(out / "real_meta.json", "w"))
    del model, pipe
    print("latents", tuple(lat.shape), flush=True)

    # 3. VAE decode.
    vae = _video_vae(pretrained_path=str(base / "Wan2.1_VAE.pth"), z_dim=16, device="cpu").eval().float()
    mean = torch.tensor(VAE_MEAN)
    std = torch.tensor(VAE_STD)
    decoded = vae.decode(lat.permute(0, 2, 1, 3, 4), [mean, 1.0 / std])
    video = (decoded[0].float() * 0.5 + 0.5).clamp(0, 1).permute(1, 0, 2, 3)[:frames]
    f32(out / "real_video.f32", video)
    print("video", tuple(video.shape), flush=True)


def rollout64(base, out):
    meta = json.loads((out / "real_meta.json").read_text())
    h, w, lf = meta["height"] // 8, meta["width"] // 8, meta["latent_frames"]
    read = lambda name: torch.from_numpy(np.fromfile(out / name, "<f4").copy())
    noise = read("real_noise.f32").view(1, lf, 16, h, w).double()
    ctx = [read(f"real_context{i}.f32").view(-1, 4096).double() for i in range(2)]
    model = load_base_dit(base).double()
    model.freqs = model.freqs  # complex128 already
    pipe = LastKVWanPipeline(model, device="cpu", dtype=torch.float64)
    lat = pipe.generate_latents(noise, [ctx[0]], [ctx[1]], steps=meta["steps"], progress=True)
    lat[0].numpy().astype("<f8").tofile(out / "real_latents_f64.f64")
    print("latents64", tuple(lat.shape), flush=True)


def base_alphas(layers, heads):
    """Fixed, per-head distinct blend logits standing in for the unpublished trained ones."""
    i = torch.arange(layers * heads, dtype=torch.float64).view(layers, heads)
    return (torch.sin(i * 0.7) * 1.5).to(torch.float32)


def load_base_dit(base):
    from safetensors.torch import load_file
    cfg = json.loads((base / "config.json").read_text())
    model = AKV2541ReuseKVCausalWanModel(
        dim=cfg["dim"], ffn_dim=cfg["ffn_dim"], freq_dim=cfg["freq_dim"], num_heads=cfg["num_heads"],
        num_layers=cfg["num_layers"], in_dim=cfg["in_dim"], out_dim=cfg["out_dim"],
        text_len=cfg["text_len"], eps=cfg["eps"], akv_mode="reusekv", v_gap=95,
        num_frame_per_block=3, force_first_local_kv_tokens=1560)
    state = load_file(str(base / "diffusion_pytorch_model.safetensors"))
    state["prev_block_alphas"] = base_alphas(cfg["num_layers"], cfg["num_heads"])
    model.load_state_dict(state, strict=True)
    d = model.dim // model.num_heads
    model.freqs = torch.cat([rope_params(1024, d - 4 * (d // 6)), rope_params(1024, 2 * (d // 6)),
                             rope_params(1024, 2 * (d // 6))], dim=1)
    return model.eval().float()


def umt5_streamed(path, ids, mask):
    """`T5Encoder.forward`, one block in f32 at a time (the f32 encoder is 23 GB)."""
    from lastkv.videogen.t5 import umt5_xxl
    with torch.device("meta"):
        enc = umt5_xxl(encoder_only=True, return_tokenizer=False, dtype=torch.bfloat16, device="meta")
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    enc.load_state_dict(state, strict=True, assign=True)
    enc.eval()
    x = enc.token_embedding.weight[ids].float()
    for i in range(len(enc.blocks)):
        block = enc.blocks[i].float()
        x = block(x, mask, pos_bias=None)
        enc.blocks[i] = torch.nn.Identity()
        del block
    x = enc.norm.float()(x)
    lens = mask.gt(0).sum(dim=1).long()
    return [u[:v] for u, v in zip(x, lens)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["tiny", "real", "rollout64"])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--size", default="320x320")
    ap.add_argument("--frames", type=int, default=33)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--prompt", default="A small sailboat moving across a calm lake at sunrise.")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    if a.mode == "tiny":
        o = Path(a.paths[0]); o.mkdir(parents=True, exist_ok=True); tiny(o)
    elif a.mode == "rollout64":
        rollout64(Path(a.paths[0]), Path(a.paths[1]))
    else:
        h, w = map(int, a.size.split("x"))
        o = Path(a.paths[1]); o.mkdir(parents=True, exist_ok=True)
        real(Path(a.paths[0]), o, h, w, a.frames, a.steps, a.prompt)
