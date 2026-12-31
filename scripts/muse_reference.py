#!/usr/bin/env python3
"""Tiny random Muse checkpoints and their transformers outputs, for `rlx-muse`.

    python3 -I scripts/muse_reference.py glimmer OUT
    python3 -I scripts/muse_reference.py glimmer15 OUT
    python3 -I scripts/muse_reference.py spark OUT
    python3 -I scripts/muse_reference.py spark-nvfp4 OUT   (experts as released)
    python3 -I scripts/muse_reference.py int4-prefix OUT DIR
    python3 -I scripts/muse_reference.py processors OUT.json

Needs torch and a transformers with `muse_glimmer` / `muse_spark` (library
classes only; no code from the model repositories runs). OUT gets an HF
checkpoint in the released tensor names plus `reference.safetensors`:

    ids, logits            text, every position, longer than the window
    hidden.{l}             residual stream after layer l
    image_px / image_grid / image_rows, video_*   vision tower
    pcm, audio_rows        audio tower (spark)
    mm_ids, mm_logits      all media in one prompt

Everything runs in float64. transformers has no Muse Glimmer 1.5 vision code;
`glimmer15` follows llama.cpp's `mtmd` (untransposed position table, 2x2 mean
pool of video patches ahead of the pixel shuffle).

`int4-prefix` runs the released INT4 weights in DIR (`muse_fetch.py prefix`):
its own dequantization, `(code + offset) * scale` per group of 256, text only,
float32. OUT gets only `reference.safetensors`.

`processors` runs transformers' `smart_resize` and frame sampling, taken from
the installed files without importing them (they need torchvision).
"""

import ast
import json
import math
import os
import random
import re
import sys

import torch
from safetensors.torch import load_file, save_file

WINDOW = 8
IMAGE, VIDEO, AUDIO = 92, 91, 38


def text_config(spark):
    c = dict(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=5,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=16,
        sliding_window=WINDOW,
        layer_types=["sliding_attention"] * 3 + ["full_attention", "sliding_attention"],
        max_position_embeddings=512,
        rope_parameters={"rope_type": "default", "rope_theta": 500000.0},
        layer_rope_theta=[500000.0] * 3 + [0, 500000.0],
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=2,
    )
    if spark:
        c.update(
            moe_intermediate_size=48,
            num_local_experts=8,
            num_experts_per_tok=3,
            moe_hidden_size=32,
            mlp_layer_types=["sparse"] * 5,
        )
    else:
        c.update(intermediate_size=96)
    return c


VISION = dict(
    patch_size=4,
    pos_emb_height=6,
    pos_emb_width=6,
    num_attention_heads=4,
    num_hidden_layers=3,
    hidden_size=32,
    intermediate_size=48,
    layer_types=["window_attention", "window_attention", "full_attention"],
)


def randomize(model):
    """Weights with every gain, gate and bias away from its neutral value."""
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for name, p in model.named_parameters():
            noise = torch.randn(p.shape, generator=g, dtype=torch.float64)
            if p.ndim >= 2:
                p.copy_(noise * (1.5 / math.sqrt(p.shape[-1])))
            else:
                p.add_(noise * 0.2)
        for name, b in model.named_buffers():
            if "correction_bias" in name:
                b.add_(torch.randn(b.shape, generator=g, dtype=torch.float64) * 0.1)
    # The checkpoint stores BF16, as released; compute from exactly those values.
    for t in list(model.parameters()) + [
        b for n, b in model.named_buffers() if "correction_bias" in n
    ]:
        t.data = t.data.bfloat16().double()


def nvfp4_experts(model):
    """Give all but the first and last layer NVFP4-valued experts; returns their
    ModelOpt tensors: two 4-bit floats a byte (low half first), an FP8 scale per
    16 values, and `scale_2` per expert and fused half."""
    e2m1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float64)
    e2m1 = torch.cat([e2m1, -e2m1])
    g = torch.Generator().manual_seed(11)
    out = {}
    layers = model.model.language_model.layers
    for l in range(1, len(layers) - 1):
        ex = layers[l].mlp.experts
        for name, parts in (("gate_up_proj", 2), ("down_proj", 1)):
            p = getattr(ex, name)
            e, r, c = p.shape
            code = torch.randint(0, 16, (e, r, c), generator=g)
            scale = (torch.rand(e, r, c // 16, generator=g) * 200 + 20).to(torch.float8_e4m3fn)
            s2 = (torch.rand(e, parts, generator=g) * 4e-4 + 2e-4).float()
            v = e2m1[code] * scale.double().repeat_interleave(16, -1)
            p.data = v * s2.double().repeat_interleave(r // parts, 1)[..., None]
            k = f"model.language_model.layers.{l}.mlp.experts.{name}"
            out[k] = (code[..., ::2] | code[..., 1::2] << 4).to(torch.uint8)
            out[k + "_weight_scale"] = scale
            out[k + "_weight_scale_2"] = s2 if parts == 2 else s2[:, 0]
    return out


def patches(gh, gw, frames, g):
    """uint8 noise, normalized: [frames/2 * gh * gw, 2 * 3 * p * p]."""
    n = 2 * 3 * VISION["patch_size"] ** 2
    x = torch.randint(0, 256, (frames // 2 * gh * gw, n), generator=g)
    return ((x.double() - 127.5) / 127.5).float().double()


def make(kind, out):
    from transformers.models.muse_glimmer import modeling_muse_glimmer as mg
    from transformers.models.muse_spark import modeling_muse_spark as ms

    spark = kind.startswith("spark")
    nvfp4 = kind == "spark-nvfp4"
    v15 = kind == "glimmer15"
    mod = ms if spark else mg
    pre = "MuseSpark" if spark else "MuseGlimmer"
    kw = dict(
        text_config=text_config(spark),
        vision_config=dict(VISION),
        out_hidden_size=VISION["hidden_size"] * 4,
        projector_hidden_size=40,
        image_token_id=IMAGE,
        video_token_id=VIDEO,
    )
    if nvfp4:
        # Whole 64-value blocks, as in the release.
        kw["text_config"].update(moe_hidden_size=64, moe_intermediate_size=64)
    if spark:
        kw.update(
            audio_token_id=AUDIO,
            audio_config=dict(
                patch_sizes=[4, 3, 2],
                hidden_sizes=[8, 16, 24],
                depths=[1, 2, 1],
                num_hidden_layers=3,
                out_hidden_size=64,
            ),
        )
    cfg = getattr(mod, pre + "Config")(**kw)
    cfg._attn_implementation = "eager"
    # The grouped kernels take no float64.
    cfg.text_config._experts_implementation = "eager"
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float64)
    model = getattr(mod, pre + "ForConditionalGeneration")(cfg).double().eval()
    randomize(model)
    packed = nvfp4_experts(model) if nvfp4 else {}
    inner = model.model
    tower = inner.vision_tower

    pool = [1]
    if v15:
        embed = tower.patch_embedder.forward
        real = mod.get_vision_interpolation_indices_and_weights
        mod.get_vision_interpolation_indices_and_weights = lambda grid, **k: real(
            grid[:, [0, 2, 1]], **k
        )
        assert embed is not None
        shuffle = tower.pixel_shuffle

        def pooled(x, grid, **k):
            f = pool[0]
            if f > 1:
                parts, at = [], 0
                for t, h, w in grid.tolist():
                    y = x[at : at + t * h * w].view(t, h // f, f, w // f, f, -1)
                    at += t * h * w
                    parts.append(y.mean((2, 4)).flatten(0, 2))
                x = torch.cat(parts)
                grid = torch.stack([grid[:, 0], grid[:, 1] // f, grid[:, 2] // f], 1)
            return shuffle(x, grid, **k)

        tower.pixel_shuffle = pooled

    def rows(px, grid, f=1):
        pool[0] = f
        y = tower(pixel_values=px, grid_thw=grid).last_hidden_state
        return inner.perception_emb_norm(inner.vision_projection(inner.vision_adapter(y)))

    g = torch.Generator().manual_seed(3)
    ref = {}
    with torch.no_grad():
        ids = torch.randint(3, 38, (1, 29), generator=g)
        o = model(input_ids=ids, output_hidden_states=True, use_cache=False)
        ref["ids"], ref["logits"] = ids[0], o.logits[0]
        # hidden_states[0] is the embedding; the last is after the final norm.
        taps = []
        hooks = [
            l.register_forward_hook(
                lambda m, a, r: taps.append(r if torch.is_tensor(r) else r[0])
            )
            for l in inner.language_model.layers
        ]
        model(input_ids=ids, use_cache=False)
        for h in hooks:
            h.remove()
        for i, h in enumerate(taps):
            ref[f"hidden.{i}"] = h[0]

        # Wider and taller than one attention window of 6 patches.
        img = torch.tensor([[1, 8, 14]])
        vid = torch.tensor([[2, 8, 4]])
        ref["image_px"], ref["image_grid"] = patches(8, 14, 2, g), img
        ref["video_px"], ref["video_grid"] = patches(8, 4, 4, g), vid
        ir = rows(ref["image_px"], img)
        vr = rows(ref["video_px"], vid, 2 if v15 else 1)
        ref["image_rows"], ref["video_rows"] = ir, vr
        seq = [2, 5, *[IMAGE] * len(ir), 7, *[VIDEO] * len(vr), 9, 11]
        emb_audio = None
        if spark:
            per = cfg.audio_config.samples_per_token
            pcm = (torch.randn(per * 40 - 5, generator=g) * 0.3).float().double()
            ref["pcm"] = pcm
            f = inner.get_audio_features(torch.nn.functional.pad(pcm, (0, 5))[None])
            ref["audio_rows"] = emb_audio = f.pooler_output
            seq += [*[AUDIO] * len(emb_audio), 13, 17]
        mm = torch.tensor([seq])
        media = (mm == IMAGE) | (mm == VIDEO) | (mm == AUDIO)
        emb = inner.get_input_embeddings()(torch.where(media, 0, mm))
        emb[mm == IMAGE], emb[mm == VIDEO] = ir, vr
        if emb_audio is not None:
            emb[mm == AUDIO] = emb_audio
        h = inner.language_model(inputs_embeds=emb, use_cache=False)
        ref["mm_ids"] = mm[0]
        lm = model(inputs_embeds=emb, use_cache=False).logits
        assert h.last_hidden_state.shape[1] == mm.shape[1]
        ref["mm_logits"] = lm[0]
        if not v15:
            # The class's own media path gives the same.
            k = dict(
                pixel_values=ref["image_px"],
                image_grid_thw=img,
                pixel_values_videos=ref["video_px"],
                video_grid_thw=vid,
            )
            if spark:
                k["input_values"] = torch.nn.functional.pad(ref["pcm"], (0, 5))[None]
            d = (model(input_ids=mm, use_cache=False, **k).logits - lm).abs().max()
            assert d < 1e-9, d

    os.makedirs(out, exist_ok=True)
    model.bfloat16().save_pretrained(out)
    if packed:
        file = os.path.join(out, "model.safetensors")
        save_file({**load_file(file), **packed}, file, {"format": "pt"})
    path = os.path.join(out, "config.json")
    raw = json.load(open(path))
    if v15:
        raw["vision_config"]["use_ij_pos_encoding"] = True
        raw["vision_config"]["video_compression_ratio"] = 4
    json.dump(raw, open(path, "w"), indent=1)
    ref = {
        k: (v.to(torch.int32) if not v.is_floating_point() else v.float()).contiguous().clone()
        for k, v in ref.items()
    }
    save_file(ref, os.path.join(out, "reference.safetensors"))
    print(kind, {k: tuple(v.shape) for k, v in ref.items()})


def int4_prefix(out, src):
    from transformers.models.muse_glimmer import modeling_muse_glimmer as mg

    raw = load_file(os.path.join(src, "model.safetensors"))
    sd = {}
    for k, v in raw.items():
        if k.endswith("weight_packed"):
            base = k[: -len("_packed")]
            q = torch.stack([v & 15, v >> 4], -1).flatten(1).float()
            s, o = raw[base + "_scale"].float(), raw[base + "_offset"].float()
            n = q.shape[1] // s.shape[1]
            v = (q + o.repeat_interleave(n, 1)) * s.repeat_interleave(n, 1)
            sd[base] = v
        elif not re.search(r"weight_(scale|offset)$", k):
            sd[k] = v.float()
    raw.clear()
    c = json.load(open(os.path.join(src, "config.json")))
    cfg = mg.MuseGlimmerTextConfig(**{**c["text_config"], "pad_token_id": None})
    cfg._attn_implementation = "eager"
    with torch.device("meta"):
        lm = mg.MuseGlimmerTextModel(cfg)
    pre = "model.language_model."
    missing, extra = lm.load_state_dict(
        {k[len(pre) :]: v for k, v in sd.items() if k.startswith(pre)}, strict=False, assign=True
    )
    assert not missing and not extra, (missing, extra)
    lm.rotary_emb = mg.MuseGlimmerTextRotaryEmbedding(cfg)
    g = torch.Generator().manual_seed(5)
    ids = torch.randint(100, cfg.vocab_size, (1, 40), generator=g)

    def run():
        h = lm(input_ids=ids, use_cache=False).last_hidden_state[0]
        x = h @ sd["lm_head.weight"].T * cfg.output_multiplier
        cap = cfg.final_logit_softcapping
        return (torch.tanh(x / cap) * cap).contiguous()

    with torch.no_grad():
        logits = run()
        # The GGUF release stores a layer norm's `1 + w` rounded to bf16.
        for k, w in lm.named_parameters():
            if re.search(r"^layers\.\d+\.\w+_layernorm\.weight$", k):
                w.copy_((1 + w).to(torch.bfloat16).float() - 1)
        gguf = run()
    os.makedirs(out, exist_ok=True)
    save_file(
        {"ids": ids[0].to(torch.int32), "logits": logits, "logits_gguf": gguf},
        os.path.join(out, "reference.safetensors"),
    )
    print("logits", tuple(logits.shape), "std", float(logits.std()))


def processors(out):
    import itertools

    import transformers

    base = os.path.join(os.path.dirname(transformers.__file__), "models", "muse_glimmer")
    src = open(os.path.join(base, "image_processing_muse_glimmer.py")).read()
    fn = next(
        n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "smart_resize"
    )
    env = {"math": math, "itertools": itertools}
    exec(ast.unparse(fn), env)
    r = random.Random(1)
    sizes = [(28, 28), (42, 42), (1080, 1920), (5, 900), (9000, 7000), (720, 1280), (14, 14)]
    sizes += [(r.randint(1, 3000), r.randint(1, 3000)) for _ in range(300)]
    # Square images tie between two grids.
    sizes += [(n, n) for n in range(15, 1500, 13)]
    resize = []
    for h, w in sizes:
        for cell, cap in [(28, 4096), (28, 144), (56, 256)]:
            resize.append([h, w, cell, cap, *env["smart_resize"](h, w, cell, cap)])
    linspace = []
    for total, n in [(48, 4), (7, 6), (100000, 96), (301, 24), (9999, 600), (2, 2)]:
        linspace.append([total, n, torch.linspace(0, total - 1, n).long().tolist()])
    json.dump({"resize": resize, "linspace": linspace}, open(out, "w"))


if __name__ == "__main__":
    kind, out = sys.argv[1:3]
    if kind == "processors":
        processors(out)
    elif kind == "int4-prefix":
        int4_prefix(out, sys.argv[3])
    else:
        make(kind, out)
