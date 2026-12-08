#!/usr/bin/env python3
# RLX — versatile ML compiler + runtime.
# Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
#
# Reference fixtures for baidu/Unlimited-SVG from the checkpoint's own
# modeling code (transformers 4.46.3, float32; --device auto|cpu|mps|cuda).
#
#   uv venv .venv-unlimited-svg --python 3.12
#   uv pip install --python .venv-unlimited-svg/bin/python torch==2.6.0 \
#     torchvision==0.21.0 transformers==4.46.3 tokenizers==0.20.3 safetensors \
#     pillow einops==0.8.2 addict==2.4.0 easydict==1.14 accelerate
#   .venv-unlimited-svg/bin/python -I scripts/unlimited_svg_reference.py \
#     --model-dir weights/ocr/unlimited-svg --image in.png --out /tmp/usvg-ref
#
# Writes into --out:
#   prepared.png   the 2048 x 2048 view (card: flatten alpha, ImageOps.pad)
#   pixels.f32     [3, 2048, 2048] normalized input
#   sam.f32        [1024, 32, 32] SAM + net_2/net_3 features
#   clip.f32       [1025, 1024] CLIP output (class token first)
#   vision.f32     [1057, 1280] projected pack (rows + newlines + separator)
#   logits.f32     [vocab] last prompt position
#   ref.json       prompt ids, greedy ids, decoded text
#   profile.json   stage times, decode tok/s, peak RSS after each stage
#   profile.txt    with --profile: torch.profiler op table (vision + prefill)
#
# Raw little-endian f32, row-major.

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def flatten_alpha(image):
    from PIL import Image

    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=48)
    ap.add_argument("--device", default="auto", help="auto|cpu|mps|cuda")
    ap.add_argument("--dtype", default="float32", help="float32|bfloat16 (the card runs bf16)")
    ap.add_argument("--profile", action="store_true", help="torch.profiler op table")
    args = ap.parse_args()

    import resource
    import time

    import numpy as np
    import torch
    from PIL import Image, ImageOps
    from transformers import AutoModel, AutoTokenizer

    if args.device == "auto":
        if torch.cuda.is_available():
            args.device = "cuda"
        elif torch.backends.mps.is_available():
            args.device = "mps"
        else:
            args.device = "cpu"
    device = torch.device(args.device)
    # The checkpoint's modeling code calls `.cuda()` unconditionally; send those
    # tensors to the chosen device instead.
    torch.Tensor.cuda = lambda self, *a, **k: self.to(device)

    dtype = getattr(torch, args.dtype)
    stages = {}

    def peak_rss_gib():
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / (1 << 30) if sys.platform == "darwin" else r / (1 << 20)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()

    def stage(name, t0):
        sync()
        stages[name] = {"seconds": round(time.perf_counter() - t0, 3), "peak_rss_gib": round(peak_rss_gib(), 2)}
        print(f"[ref] {name}: {stages[name]}", file=sys.stderr)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model_dir = str(Path(args.model_dir).resolve())
    sys.path.insert(0, model_dir)

    def save(name, t):
        t.detach().to("cpu", torch.float32).contiguous().numpy().astype("<f4").tofile(out / name)

    with Image.open(args.image) as image:
        prepared = ImageOps.pad(
            flatten_alpha(ImageOps.exif_transpose(image)),
            (2048, 2048),
            method=Image.Resampling.BICUBIC,
            color=(127, 127, 127),
        )
    prepared.save(out / "prepared.png")

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    # The shard has no safetensors metadata, which transformers 4.46 rejects;
    # the card hands the state dict over itself for the same reason.
    from safetensors.torch import load_file

    shards = sorted(Path(model_dir).glob("model*.safetensors"))
    state = {}
    for shard in shards:
        state.update(load_file(shard))
    model = AutoModel.from_pretrained(
        model_dir,
        trust_remote_code=True,
        use_safetensors=True,
        torch_dtype=dtype,
        attn_implementation="eager",
        low_cpu_mem_usage=False,
        state_dict=state,
    ).to(device).eval()
    del state
    torch.set_grad_enabled(False)
    inner = model.model
    stage("load", t0)

    # infer(crop_mode=False, image_size=2048): pad again (a no-op on a square
    # 2048 image), then BasicImageTransform(mean=0.5, std=0.5).
    arr = np.asarray(prepared.convert("RGB"), dtype=np.float32) / 255.0
    pixels = torch.from_numpy((arr - 0.5) / 0.5).permute(2, 0, 1).unsqueeze(0).to(device, dtype)
    save("pixels.f32", pixels[0])

    t0 = time.perf_counter()
    sam = inner.sam_model(pixels)
    stage("sam", t0)
    t0 = time.perf_counter()
    clip = inner.vision_model(pixels, sam)
    stage("clip", t0)
    save("sam.f32", sam[0])
    save("clip.f32", clip[0])
    feats = torch.cat((clip[:, 1:], sam.flatten(2).permute(0, 2, 1)), dim=-1)
    feats = inner.projector(feats)
    _, hw, n = feats.shape
    h = w = int(math.isqrt(hw))
    feats = feats.view(h, w, n)
    feats = torch.cat([feats, inner.image_newline[None, None, :].expand(h, 1, n)], dim=1)
    vision = torch.cat([feats.view(-1, n), inner.view_seperator[None, :]], dim=0)
    save("vision.f32", vision)

    image_token_id = 128815
    q = 2048 // 16 // 4
    text = tokenizer.encode(" SVG:", add_special_tokens=False)
    ids = [0] + ([image_token_id] * q + [image_token_id]) * q + [image_token_id] + text
    input_ids = torch.tensor([ids], device=device)
    seq_mask = input_ids == image_token_id

    # infer(crop_mode=False): zero "patches", the view as `images[0][1]`.
    images = [(torch.zeros(1, 3, 2048, 2048, device=device, dtype=dtype), pixels)]

    def forward():
        return model(
            input_ids=input_ids,
            images=images,
            images_seq_mask=seq_mask,
            images_spatial_crop=torch.tensor([[1, 1]], device=device),
            use_cache=False,
        ).logits

    t0 = time.perf_counter()
    if args.profile:
        from torch.profiler import ProfilerActivity, profile

        acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device.type == "cuda" else [])
        with profile(activities=acts, profile_memory=True, record_shapes=False) as prof:
            logits = forward()
        table = prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=25)
        (out / "profile.txt").write_text(table)
        print(table, file=sys.stderr)
    else:
        logits = forward()
    stage("vision+prefill", t0)
    save("logits.f32", logits[0, -1])

    # Per-token timestamps: generate calls its stopping criteria once per token.
    from transformers import StoppingCriteria, StoppingCriteriaList

    class Stamp(StoppingCriteria):
        def __init__(self):
            self.times = []

        def __call__(self, input_ids, scores, **kwargs):
            sync()
            self.times.append(time.perf_counter())
            return False

    stamp = Stamp()

    # Greedy decode with the model's own generate, as infer does.
    t0 = time.perf_counter()
    gen = model.generate(
        input_ids,
        images=images,
        images_seq_mask=seq_mask,
        images_spatial_crop=torch.tensor([[1, 1]], device=device),
        do_sample=False,
        max_new_tokens=args.max_new_tokens,
        no_repeat_ngram_size=0,
        repetition_penalty=1.0,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
        stopping_criteria=StoppingCriteriaList([stamp]),
    )
    new = gen[0, len(ids):].tolist()
    stage("generate", t0)
    first = stamp.times[0] - t0
    decode = (len(stamp.times) - 1) / max(stamp.times[-1] - stamp.times[0], 1e-9)
    stages["generate"].update(
        {"new_tokens": len(new), "first_token_s": round(first, 3), "decode_tok_s": round(decode, 2)}
    )
    meta = {"device": str(device), "dtype": args.dtype, "torch": torch.__version__,
            "threads": torch.get_num_threads(), "stages": stages}
    (out / "profile.json").write_text(json.dumps(meta, indent=1))
    print(f"[ref] {json.dumps(meta)}", file=sys.stderr)
    (out / "ref.json").write_text(
        json.dumps(
            {
                "prompt_ids": ids,
                "generated_ids": new,
                "text": tokenizer.decode(new, skip_special_tokens=False),
                "logits_top5": torch.topk(logits[0, -1], 5).indices.tolist(),
            },
            indent=1,
        )
    )
    print(tokenizer.decode(new, skip_special_tokens=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
