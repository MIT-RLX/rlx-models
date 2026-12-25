#!/usr/bin/env python3
"""Reference dumps for rlx-clip parity: transformers' CLIP on the CPU, float32.

    pip install torch transformers safetensors pillow numpy
    # the committed fixtures: tiny random models, preprocessing, tokenizer
    python3 scripts/clip_dump_reference.py tiny crates/rlx-clip/tests/fixtures
    # a real checkpoint (config.json, weights, tokenizer and preprocessor files)
    python3 scripts/clip_dump_reference.py real MODEL_DIR OUT_DIR photo1.jpg [photo2.jpg ...] [--no-float64]

`real` writes OUT_DIR/reference.safetensors: per image `rgb_<i>` (decoded, [h, w, 3] u8)
and `pixels_<i>`; `image_embeds` and `text_embeds` (projected, not normalised),
`logits_per_image`, `probs`; texts and their ids as JSON metadata. Every image also
appears as two odd-sized crops, which tell truncating from rounding resize arithmetic.
It also saves the text tower alone, as a CLIPTextModelWithProjection, in
OUT_DIR/text_model, and prints how far float32 is from float64 (--no-float64 saves the
memory this takes).
"""
import io
import json
import os
import struct
import sys
import tempfile
import zlib

# only the PIL-backed image processor is used
sys.modules["torchvision"] = None

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file
from transformers import (
    CLIPConfig,
    CLIPImageProcessorPil,
    CLIPModel,
    CLIPTextConfig,
    CLIPTextModelWithProjection,
    CLIPTokenizer,
    CLIPVisionConfig,
    CLIPVisionModelWithProjection,
)

TEXTS = [
    "a photo of a cat",
    "a photo of a dog",
    "two cats sleeping on a pink couch",
    "",
    "  A   PHOTO\tof\n\n a CAT!!  ",
    "it's the dog's bowl; they'll say we've 1234 bowls, i'd guess...",
    "café cafe\N{COMBINING ACUTE ACCENT} naïve Ångström ẞ İstanbul",
    "一只猫在沙发上 Кошка قطة हिन्दी",
    "🐱🐶 👨\N{ZERO WIDTH JOINER}👩\N{ZERO WIDTH JOINER}👧 100% #1 @home $5.00 ½ ² Ⅷ",
    "x\N{NO-BREAK SPACE}y\N{IDEOGRAPHIC SPACE}z\N{ZERO WIDTH SPACE}w \0 tail",
    "<|startoftext|> inner <|endoftext|> after",
    "under_score snake_case CamelCase http://example.com/a?b=c&d",
    "one two three four five six seven eight nine ten " * 12,
]


def save(path, tensors, **meta):
    tensors = {k: v.contiguous().clone() for k, v in tensors.items()}
    save_file(tensors, path, metadata={k: v if isinstance(v, str) else json.dumps(v) for k, v in meta.items()})
    os.chmod(path, 0o644)
    print(path, os.path.getsize(path))


def bytes_tensor(b):
    return torch.from_numpy(np.frombuffer(b, np.uint8).copy())


def randomize(model, seed):
    """Weights large enough for every layer to matter (the default init is near identity)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name == "logit_scale":
                p.fill_(3.0)
            elif "norm" in name or "layrnorm" in name:
                p.copy_((1.0 if name.endswith("weight") else 0.0) + 0.3 * torch.randn(p.shape, generator=g))
            else:
                std = 0.3 if p.ndim == 1 or "embedding" in name else 1.5 * p.shape[-1] ** -0.5
                p.copy_(std * torch.randn(p.shape, generator=g))
    return model.eval()


def checkpoint(model):
    """What save_pretrained writes."""
    with tempfile.TemporaryDirectory() as d:
        model.save_pretrained(d)
        weights = load_file(os.path.join(d, "model.safetensors"))
        with open(os.path.join(d, "config.json"), encoding="utf-8") as f:
            config = f.read()
    return {f"model.{k}": v for k, v in weights.items()}, config


def tiny_ids(eos, pad, seed, top):
    """Sequences of 16, 2, 5 and 9 tokens; body ids stay below `top` and are not `eos`."""
    g = np.random.default_rng(seed)
    ids = np.full((4, 16), pad, np.int64)
    for i, n in enumerate([16, 2, 5, 9]):
        body = g.integers(3, top, n - 2)
        ids[i, :n] = [97, *np.where(body == eos, eos + 1, body), eos]
    return torch.from_numpy(ids)


def tiny(out):
    os.makedirs(out, exist_ok=True)
    text = dict(vocab_size=99, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4,
                max_position_embeddings=16)
    vision = dict(hidden_size=36, intermediate_size=56, num_hidden_layers=2, num_attention_heads=3, image_size=16,
                  patch_size=4)
    variants = {
        # OpenAI: quick_gelu, the legacy end token (pooling at the highest id)
        "openai": (dict(hidden_act="quick_gelu", eos_token_id=2, bos_token_id=0), {}, 98, 0),
        # LAION's activation; a true end token below other ids and equal to the padding;
        # an image size that is not a multiple of the patch
        "gelu": (dict(hidden_act="gelu", eos_token_id=50, pad_token_id=50), dict(image_size=18), 50, 50),
    }
    for seed, (name, (t, v, eos, pad)) in enumerate(variants.items()):
        v = vision | v | {"hidden_act": t["hidden_act"]}
        m = randomize(CLIPModel(CLIPConfig(text_config=text | t, vision_config=v, projection_dim=24)), seed)
        px = torch.randn(3, 3, v["image_size"], v["image_size"], generator=torch.Generator().manual_seed(seed))
        ids = tiny_ids(eos, pad, seed, 97)
        with torch.no_grad():
            ref = {
                "pixels": px,
                "ids": ids,
                "image_embeds": m.get_image_features(px).pooler_output,
                "text_embeds": m.get_text_features(ids).pooler_output,
                "logits_per_image": m(input_ids=ids, pixel_values=px).logits_per_image,
            }
        w, config = checkpoint(m)
        save(os.path.join(out, f"tiny_{name}.safetensors"), w | ref, config=config)

    cfg = CLIPTextConfig(**text, projection_dim=20, hidden_act="gelu", eos_token_id=2)
    m = randomize(CLIPTextModelWithProjection(cfg), 7)
    ids = tiny_ids(98, 0, 7, 97)
    w, config = checkpoint(m)
    with torch.no_grad():
        ref = {"ids": ids, "text_embeds": m(ids).text_embeds}
    save(os.path.join(out, "tiny_text.safetensors"), w | ref, config=config)

    m = randomize(CLIPVisionModelWithProjection(CLIPVisionConfig(**vision, projection_dim=20)), 8)
    px = torch.randn(2, 3, 16, 16, generator=torch.Generator().manual_seed(8))
    w, config = checkpoint(m)
    with torch.no_grad():
        ref = {"pixels": px, "image_embeds": m(px).image_embeds}
    save(os.path.join(out, "tiny_vision.safetensors"), w | ref, config=config)

    tiny_preprocess(os.path.join(out, "preprocess.safetensors"))
    tiny_tokenizer(os.path.join(out, "tokenizer.safetensors"))


def png16(a):
    """A 16-bit RGB or RGBA PNG, which Pillow reads but does not write."""
    h, w, c = a.shape
    raw = b"".join(b"\0" + r.astype(">u2").tobytes() for r in a)

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    head = struct.pack(">IIBBBBB", w, h, 16, {3: 2, 4: 6}[c], 0, 0, 0)
    parts = [chunk(b"IHDR", head), chunk(b"IDAT", zlib.compress(raw)), chunk(b"IEND", b"")]
    return b"\x89PNG\r\n\x1a\n" + b"".join(parts)


def tiny_preprocess(path):
    g = np.random.default_rng(0)

    def picture(w, h, c, top=255):
        y, x = np.mgrid[0:h, 0:w]
        waves = [np.sin(x / (3 + k)) * np.cos(y / (5 - k)) + 0.4 * g.standard_normal((h, w)) for k in range(c)]
        return np.clip((np.stack(waves, -1) + 1) * top / 2, 0, top)

    def png(a):
        b = io.BytesIO()
        Image.fromarray(a.astype(np.uint8).squeeze()).save(b, "PNG")
        return b.getvalue()

    images = {
        "wide": png(picture(97, 61, 3)),
        "tall": png(picture(45, 83, 3)),
        "tower": png(picture(23, 71, 3)),
        "small": png(picture(13, 9, 3)),
        "square": png(picture(16, 16, 3)),
        "grey": png(picture(50, 37, 1)),
        "rgba": png(picture(40, 33, 4)),
        "la": png(picture(31, 40, 2)),
        "rgb16": png16(picture(29, 41, 3, 65535)),
        "rgba16": png16(picture(35, 26, 4, 65535)),
    }
    configs = {
        # the published files' form
        "clip": {"crop_size": 16, "do_center_crop": True, "do_normalize": True, "do_resize": True,
                 "image_mean": [0.48145466, 0.4578275, 0.40821073], "image_std": [0.26862954, 0.26130258, 0.27577711],
                 "resample": 3, "size": 16},
        # newer files' form; a crop larger than the image; other filters
        "padded": {"size": {"shortest_edge": 11}, "crop_size": {"height": 16, "width": 16}, "resample": 2,
                   "do_convert_rgb": True, "rescale_factor": 0.00392156862745098},
        "exact": {"size": {"height": 16, "width": 16}, "do_center_crop": False, "resample": 1, "do_normalize": False},
    }
    out = {}
    for name, b in images.items():
        out[f"png_{name}"] = bytes_tensor(b)
        for c, cfg in configs.items():
            im = Image.open(io.BytesIO(b))
            out[f"{c}_{name}"] = CLIPImageProcessorPil(**cfg)(images=im, return_tensors="pt")["pixel_values"][0]
    save(path, out, **configs)


def tiny_tokenizer(path):
    """A small BPE vocabulary in CLIP's format, its merges learnt from TEXTS."""
    from tokenizers import pre_tokenizers

    letters = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = letters + [c + "</w>" for c in letters]
    words = [[*w[:-1], w[-1] + "</w>"] for t in TEXTS for w in t.lower().split() if w.isascii() and w.isalpha()]
    merges = []
    for _ in range(60):
        pairs = {}
        for w in words:
            for p in zip(w, w[1:]):
                pairs[p] = pairs.get(p, 0) + 1
        best = max(sorted(pairs), key=pairs.get)
        merges.append(best)
        vocab.append("".join(best))
        for w in words:
            i = 0
            while i + 1 < len(w):
                if (w[i], w[i + 1]) == best:
                    w[i : i + 2] = ["".join(best)]
                i += 1
    vocab = {t: i for i, t in enumerate(dict.fromkeys(vocab + ["<|startoftext|>", "<|endoftext|>"]))}
    tk = CLIPTokenizer(vocab=vocab, merges=merges, model_max_length=77)
    ids = [tk(t, truncation=True, max_length=77)["input_ids"] for t in TEXTS]
    files = {
        "vocab.json": json.dumps(vocab, ensure_ascii=False),
        "merges.txt": "#version: 0.2\n" + "".join(f"{a} {b}\n" for a, b in merges),
        "tokenizer.json": tk.backend_tokenizer.to_str(),
    }
    save(path, {k: bytes_tensor(v.encode()) for k, v in files.items()}, texts=TEXTS, ids=ids)


def real(model_dir, out, photos, float64=True):
    os.makedirs(out, exist_ok=True)
    ims = []
    for f in photos:
        a = np.asarray(Image.open(f).convert("RGB"))
        h, w = a.shape[:2]
        ims += [a, a[: h * 3 // 5 | 1, : w - 6], a[: h - 9, : w * 5 // 8 | 1]]
    proc = CLIPImageProcessorPil.from_pretrained(model_dir)
    px = proc(images=[Image.fromarray(a) for a in ims], return_tensors="pt")["pixel_values"]
    tk = CLIPTokenizer.from_pretrained(model_dir)
    enc = tk(TEXTS, truncation=True, padding=True, return_tensors="pt")
    ids = [tk(t, truncation=True)["input_ids"] for t in TEXTS]
    m = CLIPModel.from_pretrained(model_dir, dtype=torch.float32).eval()

    def run(m, px):
        with torch.no_grad():
            o = m(**enc, pixel_values=px)
            return {
                "image_embeds": m.get_image_features(px).pooler_output,
                "text_embeds": m.get_text_features(**enc).pooler_output,
                "logits_per_image": o.logits_per_image,
                "probs": o.logits_per_image.softmax(-1),
            }

    ref = run(m, px)
    text = CLIPTextModelWithProjection.from_pretrained(model_dir, dtype=torch.float32)
    text.save_pretrained(os.path.join(out, "text_model"))
    del text
    exact = run(m.double(), px.double()) if float64 else {}
    for k, v in ref.items() if float64 else ():
        d = (v.double() - exact[k]).abs().max() / exact[k].abs().max()
        print(f"{k}: float32 against float64: max error {d:.1e} of the largest value")
    for i, a in enumerate(ims):
        ref[f"rgb_{i}"], ref[f"pixels_{i}"] = torch.from_numpy(a.copy()), px[i]
    save(os.path.join(out, "reference.safetensors"), ref, texts=TEXTS, ids=ids)


if __name__ == "__main__":
    if sys.argv[1:2] == ["tiny"] and len(sys.argv) == 3:
        tiny(sys.argv[2])
    elif sys.argv[1:2] == ["real"] and len(sys.argv) > 4:
        photos = [a for a in sys.argv[4:] if a != "--no-float64"]
        real(sys.argv[2], sys.argv[3], photos, float64=len(photos) == len(sys.argv) - 4)
    else:
        sys.exit(__doc__)
