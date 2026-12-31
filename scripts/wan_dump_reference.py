#!/usr/bin/env python3
"""Reference tensors for crates/rlx-wan, from diffusers and transformers.

    wan_dump_reference.py tiny    OUT_DIR           fixtures of small random models
    wan_dump_reference.py names   OUT_DIR HEADERS   diffusers' own renaming of the original names
    wan_dump_reference.py headers OUT_DIR HEADERS   names, types and shapes of published files
    wan_dump_reference.py text OUT ENCODER.gguf TOKENIZER_DIR PROMPT NEGATIVE
    wan_dump_reference.py dit  OUT TEXT TRANSFORMER.gguf CONFIG.json --size WxHxF [--steps N]
                               [--guidance G] [--shift S] [--forward] [--stream]
    wan_dump_reference.py vae  OUT VAE.safetensors LATENTS [--wan22 vae2_2.py --config CONFIG.json]
    wan_dump_reference.py png  VAE_OUT DIR          the frames of a vae output

HEADERS is a directory of {name}.json files, each a safetensors header or the like for GGUF
({tensor: {dtype, shape}}), fetched with HTTP range requests; list.txt there says which file each is.

The tiny models have no stored weights: every value is a hash of the tensor's name and position
(`synth`), which the Rust tests repeat. The real-weight commands dequantize to f32; --stream keeps
one block in memory at a time.

Needs torch, diffusers >= 0.43, transformers >= 5, gguf, safetensors, sentencepiece, pillow, ftfy.
"""

import argparse
import json
import math
import os
import re
import tempfile
import time

import numpy as np
import torch
from safetensors.torch import load_file, save_file

MASK = (1 << 64) - 1


def uniform(name, n):
    """n values in [-1, 1), reproducible in any language with 64-bit integers."""
    seed = 0xCBF29CE484222325
    for b in name.encode():
        seed = ((seed ^ b) * 0x100000001B3) & MASK
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + np.arange(1, n + 1, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(40)).astype(np.float64) / 2.0**23 - 1.0


def data(name, *shape):
    return torch.from_numpy(uniform(name, int(np.prod(shape))).astype(np.float32).reshape(shape))


def synth(name, shape, seed=""):
    """The weight `name` of a tiny model."""
    u = uniform(seed + name, int(np.prod(shape)))
    if name.endswith("gamma") or (len(shape) == 1 and name.endswith(".weight")):
        v = 1.0 + 0.2 * u
    elif name.endswith(".bias"):
        v = 0.1 * u
    elif name.endswith("scale_shift_table") or "relative_attention_bias" in name:
        v = 0.5 * u
    elif name == "shared.weight":
        v = u
    else:
        v = u * math.sqrt(3.0 / float(np.prod(shape[1:])))
    return torch.from_numpy(v.astype(np.float32).reshape(shape))


def fill(module, seed="", alias=()):
    state = {k: synth(k, tuple(v.shape), seed) for k, v in module.state_dict().items() if k not in alias}
    missing, unexpected = module.load_state_dict(state, strict=False)
    assert set(missing) <= set(alias) and not unexpected, (missing, unexpected)
    module.eval().requires_grad_(False)
    return {k: list(v.shape) for k, v in state.items()}


def save(path, tensors, **meta):
    tensors = {k: v.detach().contiguous().clone() for k, v in tensors.items()}
    save_file(tensors, path, metadata={k: v if isinstance(v, str) else json.dumps(v) for k, v in meta.items()})
    print("wrote", path, os.path.getsize(path))


DIT = dict(
    patch_size=[1, 2, 2], num_attention_heads=2, attention_head_dim=16, in_channels=4, out_channels=4,
    text_dim=32, freq_dim=32, ffn_dim=64, num_layers=2, cross_attn_norm=True,
    qk_norm="rms_norm_across_heads", eps=1e-6, image_dim=None, added_kv_proj_dim=None, rope_max_seq_len=1024,
    pos_embed_seq_len=None,
)  # fmt: skip
VAE21 = dict(
    base_dim=8, z_dim=4, dim_mult=[1, 2, 4, 4], num_res_blocks=2, attn_scales=[],
    temperal_downsample=[False, True, True], dropout=0.0,
    latents_mean=[0.1, -0.2, 0.3, 0.0], latents_std=[1.5, 0.5, 2.0, 1.0],
)  # fmt: skip
VAE22 = dict(
    VAE21, decoder_base_dim=12, is_residual=True, in_channels=12, out_channels=12, patch_size=2,
    scale_factor_spatial=16, scale_factor_temporal=4,
)  # fmt: skip
UMT5 = dict(
    vocab_size=40, d_model=32, d_kv=8, d_ff=48, num_layers=3, num_heads=3, relative_attention_num_buckets=32,
    relative_attention_max_distance=128, layer_norm_epsilon=1e-6, feed_forward_proj="gated-gelu",
    is_encoder_decoder=False, use_cache=False,
)  # fmt: skip
PROMPT = "A small  cat walks &amp; sleeps “on” the mat."
NEGATIVE = "blurred, static"
CORPUS = [
    "a small cat walks on the mat and sleeps", "the small dog runs & the cat walks", "blurred static picture of a cat",
    'the "static" mat, a blurred dog. walks and runs', "sleeps on the small mat; a dog sleeps, a cat runs",
]  # fmt: skip


def transformer(config, seed=""):
    from diffusers import WanTransformer3DModel

    m = WanTransformer3DModel(**config)
    return m, fill(m, seed)


def vae(config):
    from diffusers import AutoencoderKLWan

    m = AutoencoderKLWan(**config)
    return m, fill(m)


def tiny_transformers(out):
    text = torch.zeros(1, 512, DIT["text_dim"])
    text[0, :7] = data("text", 7, DIT["text_dim"])
    for name, extra in [("t2v", {}), ("i2v", {"in_channels": 12})]:
        config = dict(DIT, **extra)
        m, shapes = transformer(config)
        x = data("latents", 1, config["in_channels"], 3, 4, 6)
        one = m(x, torch.tensor([437.0]), text, return_dict=False)[0]
        tensors = {"one": one[0]}
        if name == "t2v":
            # TI2V-5B: a timestep per token, here three frames of 2 x 3.
            per_token = torch.tensor([0.0, 437.0, 812.0]).repeat_interleave(6)[None]
            tensors["per_frame"] = m(x, per_token, text, return_dict=False)[0][0]
        save(f"{out}/transformer_{name}.safetensors", tensors, config=config, shapes=shapes)


def tiny_vaes(out):
    for name, config, (h, w) in [("vae21", VAE21, (2, 3)), ("vae22", VAE22, (1, 2))]:
        m, shapes = vae(config)
        mean = torch.tensor(config["latents_mean"])[:, None, None, None]
        std = torch.tensor(config["latents_std"])[:, None, None, None]
        z = data("z", config["z_dim"], 3, h, w)
        frames = m.decode((z * std + mean)[None], return_dict=False)[0][0]
        s = 16 if name == "vae22" else 8
        video = data("video", 3, 9, h * s, w * s)
        latents = m.encode(video[None], return_dict=False)[0].mode()[0]
        save(
            f"{out}/{name}.safetensors",
            {"decoded": frames, "encoded": (latents - mean) / std},
            config=config,
            shapes=shapes,
        )


def tiny_text(out):
    import sentencepiece as spm
    from diffusers.pipelines.wan.pipeline_wan import prompt_clean
    from transformers import UMT5Config, UMT5EncoderModel

    with tempfile.TemporaryDirectory() as tmp:
        spm.SentencePieceTrainer.train(
            sentence_iterator=iter(CORPUS * 20), model_prefix=f"{tmp}/m", vocab_size=UMT5["vocab_size"], pad_id=0,
            eos_id=1, unk_id=2, bos_id=-1, normalization_rule_name="identity", remove_extra_whitespaces=False,
            minloglevel=2, num_threads=1,
        )  # fmt: skip
        with open(f"{tmp}/m.model", "rb") as f:
            model = f.read()
    sp = spm.SentencePieceProcessor(model_proto=model)
    m = UMT5EncoderModel(UMT5Config(**UMT5))
    shapes = fill(m, alias=("encoder.embed_tokens.weight",))
    ids = [sp.encode(prompt_clean(p)) + [1] for p in (PROMPT, NEGATIVE)]
    n = max(map(len, ids))
    pad = torch.tensor([i + [0] * (n - len(i)) for i in ids])
    mask = torch.tensor([[1] * len(i) + [0] * (n - len(i)) for i in ids])
    states = m(pad, attention_mask=mask).last_hidden_state
    states = [s[: len(i)] for s, i in zip(states, ids)]
    save(
        f"{out}/umt5.safetensors",
        {
            "spiece_model": torch.frombuffer(bytearray(model), dtype=torch.uint8),
            "prompt_ids": torch.tensor(ids[0]),
            "negative_ids": torch.tensor(ids[1]),
            "prompt": states[0],
            "negative": states[1],
        },
        config=dict(UMT5, model_type="umt5"),
        shapes=shapes,
        prompt=PROMPT,
        negative=NEGATIVE,
    )
    full = torch.zeros(2, 512, UMT5["d_model"])
    for f, s in zip(full, states):
        f[: len(s)] = s
    return full


def unipc(shift):
    from diffusers import UniPCMultistepScheduler

    return UniPCMultistepScheduler(
        prediction_type="flow_prediction", use_flow_sigmas=True, num_train_timesteps=1000, flow_shift=shift
    )


def euler(shift):
    from diffusers import FlowMatchEulerDiscreteScheduler

    return FlowMatchEulerDiscreteScheduler(shift=shift)


def tiny_schedules(out):
    tensors = {}
    for name, make in [("unipc", unipc), ("euler", euler)]:
        for steps, shift in [(1, 3.0), (2, 5.0), (3, 12.0), (12, 3.0), (50, 5.0)]:
            s = make(shift)
            s.set_timesteps(steps)
            x = data("noise", 1, 24)
            for t in s.timesteps:
                # Any smooth function of the sample and the time.
                v = 0.7 * x + torch.sin(x * 3.0) * float(t) / 1000.0 - 0.2
                x = s.step(v, t, x, return_dict=False)[0]
            key = f"{name}.{steps}.{shift:g}"
            tensors.update({f"{key}.t": s.timesteps.float(), f"{key}.sigma": s.sigmas.float(), f"{key}.x": x[0]})
    tensors["randn"] = torch.randn(1, 4, 3, 2, 3, generator=torch.Generator().manual_seed(1234)).flatten()
    save(f"{out}/schedules.safetensors", tensors)


def tiny_pipelines(out, text):
    from diffusers import WanImageToVideoPipeline, WanPipeline
    from PIL import Image

    prompt, negative = text[:1], text[1:]
    vae21, vae22 = vae(VAE21)[0], vae(VAE22)[0]
    t2v, low = transformer(DIT)[0], transformer(DIT, "low:")[0]
    wide = dict(DIT, in_channels=12)
    i2v, i2v_low = transformer(wide)[0], transformer(wide, "low:")[0]
    rgb = ((data("picture", 48, 72, 3).numpy() + 1) * 127.5).astype(np.uint8)
    picture = Image.fromarray(rgb)
    none = dict(tokenizer=None, text_encoder=None)
    runs = {
        "t2v21": (WanPipeline, dict(vae=vae21, transformer=t2v), (32, 48, 5), 3.0, {}),
        "t2va14b": (WanPipeline, dict(vae=vae21, transformer=t2v, transformer_2=low, boundary_ratio=0.875),
                    (32, 48, 5), 12.0, dict(guidance_scale_2=3.0)),
        "i2va14b": (WanImageToVideoPipeline, dict(vae=vae21, transformer=i2v, transformer_2=i2v_low, boundary_ratio=0.9),
                    (32, 48, 9), 5.0, dict(guidance_scale_2=2.5)),
        "t2v5b": (WanPipeline, dict(vae=vae22, transformer=t2v, expand_timesteps=True), (32, 64, 5), 5.0, {}),
        "i2v5b": (WanImageToVideoPipeline, dict(vae=vae22, transformer=t2v, expand_timesteps=True), (64, 96, 5), 5.0, {}),
    }  # fmt: skip
    tensors = {}
    for name, (cls, parts, (h, w, f), shift, more) in runs.items():
        pipe = cls(**none, **parts, scheduler=unipc(shift))
        pipe.set_progress_bar_config(disable=True)
        s = pipe.vae_scale_factor_spatial
        if cls is WanImageToVideoPipeline:
            more = dict(more, image=picture)
        args = dict(
            prompt_embeds=prompt, negative_prompt_embeds=negative, height=h, width=w, num_frames=f,
            num_inference_steps=6, guidance_scale=4.0, latents=data("noise", 1, 4, (f - 1) // 4 + 1, h // s, w // s), **more,
        )  # fmt: skip
        tensors[f"{name}.latents"] = pipe(**args, output_type="latent").frames[0]
        frames = pipe(**args, output_type="np").frames[0]
        tensors[f"{name}.frames"] = torch.from_numpy((frames * 255).round().astype(np.uint8))
    save(f"{out}/pipelines.safetensors", tensors)


def tiny(a):
    os.makedirs(a.out, exist_ok=True)
    tiny_transformers(a.out)
    tiny_vaes(a.out)
    tiny_schedules(a.out)
    tiny_pipelines(a.out, tiny_text(a.out))


def names(a):
    """original name -> diffusers name, by diffusers' single-file converters."""
    from diffusers.loaders.single_file_utils import (
        convert_wan_transformer_to_diffusers,
        convert_wan_vae_to_diffusers,
    )

    out = []
    for kind, header, convert in [
        ("transformer", "c_t2v13", convert_wan_transformer_to_diffusers),
        ("vae", "vae21", convert_wan_vae_to_diffusers),
    ]:
        with open(f"{a.headers}/{header}.json") as f:
            keys = [k.removeprefix("model.diffusion_model.") for k in json.load(f) if k != "__metadata__"]
        keys = [k for k in keys if not re.match(r"blocks\.([2-9]|1\d|2[0-8])\.", k)]
        for new, old in convert({k: k for k in keys}).items():
            out.append(f"{kind} {old} {new}")
    with open(f"{a.out}/names.list", "w") as f:
        f.write("\n".join(sorted(out)) + "\n")
    print(len(out), "names")


GGML = {0: "F32", 1: "F16", 8: "Q8_0", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 30: "BF16"}


def headers(a):
    """One paragraph per file; tensors that differ only in their first number share a line."""
    with open(f"{a.headers}/list.txt") as f:
        listed = [line.split() for line in f if line.strip()]
    out = []
    for key, repo, path in listed:
        if path.endswith(".json"):
            continue
        with open(f"{a.headers}/{key}.json") as f:
            header = json.load(f)
        meta = header.pop("__metadata__", None) or {}
        groups = {}
        for name, t in header.items():
            shape = meta.get(f"comfy.gguf.orig_shape.{name}", t["shape"])
            dtype = GGML[t["dtype"]] if isinstance(t["dtype"], int) else t["dtype"]
            number = re.search(r"(?<=\.)\d+(?=\.)", name)
            pattern = name[: number.start()] + "#" + name[number.end() :] if number else name
            groups.setdefault((pattern, dtype, "x".join(map(str, shape)) or "-"), []).append(
                int(number.group()) if number else None
            )
        out.append(f"= {key} {repo} {path}")
        for (pattern, dtype, shape), numbers in groups.items():
            spans = []
            for n in sorted(n for n in numbers if n is not None):
                if spans and spans[-1][1] == n - 1:
                    spans[-1][1] = n
                else:
                    spans.append([n, n])
            text = ",".join(f"{x}-{y}" for x, y in spans)
            out.append(f"{pattern} {dtype} {shape} {text}".rstrip())
    with open(f"{a.out}/headers.list", "w") as f:
        f.write("\n".join(out) + "\n")
    print(len(out), "lines")


def q4k(b):
    """gguf's Q4_K dequantization over a whole tensor at once, as Q6_K below."""
    lo, hi, mix = b[:, 4:8], b[:, 8:12], b[:, 12:16]
    scale = torch.cat([lo & 63, (mix & 15) | ((lo >> 2) & 48)], 1).float()
    floor = torch.cat([hi & 63, (mix >> 4) | ((hi >> 2) & 48)], 1).float()
    unit = b[:, :4].contiguous().view(torch.float16).float()
    q = b[:, 16:].reshape(-1, 4, 1, 32)
    q = torch.cat([q & 15, q >> 4], 2).reshape(-1, 8, 32)
    return q.float().mul_((unit[:, :1] * scale)[..., None]).sub_((unit[:, 1:] * floor)[..., None])


def q6k(b):
    scale = b[:, 192:208].contiguous().view(torch.int8).float()
    unit = b[:, 208:].contiguous().view(torch.float16).float()
    low, high = b[:, :128].reshape(-1, 2, 1, 64), b[:, 128:192].reshape(-1, 2, 1, 32)
    low = torch.cat([low & 15, low >> 4], 2).reshape(-1, 8, 32)
    high = torch.cat([(high >> s) & 3 for s in (0, 2, 4, 6)], 2).reshape(-1, 8, 32)
    q = (low | (high << 4)).reshape(-1, 16, 16).float().sub_(32)
    return q.mul_((unit * scale)[..., None])


def q2k(b):
    units = b[:, 80:].contiguous().view(torch.float16).float()
    scale, floor = (b[:, :16] & 15).float() * units[:, :1], (b[:, :16] >> 4).float() * units[:, 1:]
    q = b[:, 16:80].reshape(-1, 2, 1, 32)
    q = torch.cat([(q >> s) & 3 for s in (0, 2, 4, 6)], 2).reshape(-1, 16, 16).float()
    return q.mul_(scale[..., None]).sub_(floor[..., None])


FAST = {10: (q2k, 84), 12: (q4k, 144), 14: (q6k, 210)}


class Gguf:
    def __init__(self, path):
        from gguf import GGUFReader

        self.reader = GGUFReader(path)
        self.tensors = {t.name: t for t in self.reader.tensors}

    def load(self, name):
        from gguf import quants

        t = self.tensors[name]
        field = self.reader.get_field(f"comfy.gguf.orig_shape.{name}")
        shape = [int(field.parts[i][0]) for i in field.data] if field else [int(d) for d in t.shape[::-1]]
        if int(t.tensor_type) in FAST:
            decode, size = FAST[int(t.tensor_type)]
            blocks = np.array(t.data, dtype=np.uint8).reshape(-1, size)
            v = decode(torch.from_numpy(blocks))
            some = quants.dequantize(blocks[:64], t.tensor_type)
            assert np.array_equal(v[:64].numpy().ravel(), some.ravel()), name
            return v.reshape(shape)
        if int(t.tensor_type) == 30:
            v = (np.asarray(t.data).view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        else:
            v = quants.dequantize(t.data, t.tensor_type)
        return torch.from_numpy(np.array(v, dtype=np.float32).reshape(shape))


UMT5_KEYS = {
    "attn_q": "0.SelfAttention.q", "attn_k": "0.SelfAttention.k", "attn_v": "0.SelfAttention.v",
    "attn_o": "0.SelfAttention.o", "attn_rel_b": "0.SelfAttention.relative_attention_bias",
    "attn_norm": "0.layer_norm", "ffn_gate": "1.DenseReluDense.wi_0", "ffn_up": "1.DenseReluDense.wi_1",
    "ffn_down": "1.DenseReluDense.wo", "ffn_norm": "1.layer_norm",
}  # fmt: skip


def stream(blocks, load):
    """Load each block just before it runs and drop it after."""

    def before(i):
        def hook(module, *_):
            module.load_state_dict(load(i), assign=True)

        return hook

    def after(module, *_):
        module.to("meta")

    for i, b in enumerate(blocks):
        b.register_forward_pre_hook(before(i))
        b.register_forward_hook(after)


def text(a):
    from diffusers.pipelines.wan.pipeline_wan import prompt_clean
    from gguf import quants
    from transformers import AutoTokenizer, UMT5Config, UMT5EncoderModel

    g = Gguf(a.encoder)
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    config = UMT5Config(
        vocab_size=256384, d_model=4096, d_kv=64, d_ff=10240, num_layers=24, num_heads=64, layer_norm_epsilon=1e-6,
        feed_forward_proj="gated-gelu", is_encoder_decoder=False, use_cache=False,
    )  # fmt: skip
    with torch.device("meta"):
        m = UMT5EncoderModel(config).eval()
    batch = tok(
        [prompt_clean(p) for p in (a.prompt, a.negative)], padding="max_length", max_length=512, truncation=True,
        return_attention_mask=True, return_tensors="pt",
    )  # fmt: skip
    lens = batch.attention_mask.sum(1).tolist()
    n = max(lens)
    # The table is 4 GB in f32: only the rows in use.
    used, index = batch.input_ids[:, :n].unique(return_inverse=True)
    t = g.tensors["token_embd.weight"]
    rows = torch.from_numpy(np.array(quants.dequantize(t.data[used.numpy()], t.tensor_type), dtype=np.float32))
    m.encoder.final_layer_norm.weight = torch.nn.Parameter(g.load("enc.output_norm.weight"))

    def load(i):
        return {f"layer.{new}.weight": g.load(f"enc.blk.{i}.{old}.weight") for old, new in UMT5_KEYS.items()}

    stream(m.encoder.block, load)
    t0 = time.time()
    states = m.encoder(inputs_embeds=rows[index], attention_mask=batch.attention_mask[:, :n]).last_hidden_state
    tensors = {}
    for i, key in enumerate(["prompt", "negative"]):
        tensors[key] = states[i, : lens[i]]
        tensors[f"{key}_ids"] = batch.input_ids[i, : lens[i]]
    save(a.out, tensors, prompt=a.prompt, negative=a.negative)
    print(f"{time.time() - t0:.1f}s", lens)


def dit(a):
    from diffusers import WanTransformer3DModel
    from diffusers.loaders.single_file_utils import convert_wan_transformer_to_diffusers

    w, h, f = map(int, a.size.split("x"))
    g = Gguf(a.transformer)
    with open(a.config) as file:
        config = {k: v for k, v in json.load(file).items() if not k.startswith("_")}
    with torch.device("meta"):
        m = WanTransformer3DModel(**config).eval()
    keys = convert_wan_transformer_to_diffusers({k: k for k in g.tensors})
    rest = {new: g.load(old) for new, old in keys.items() if not new.startswith("blocks.")}
    m.load_state_dict(rest, strict=False, assign=True)
    m.rope = type(m.rope)(config["attention_head_dim"], config["patch_size"], config["rope_max_seq_len"])

    def load(i):
        p = f"blocks.{i}."
        return {new[len(p) :]: g.load(old) for new, old in keys.items() if new.startswith(p)}

    if a.stream:
        stream(m.blocks, load)
    else:
        for i, b in enumerate(m.blocks):
            b.load_state_dict(load(i), assign=True)
    states = load_file(a.text)
    text = torch.zeros(2, 512, config["text_dim"])
    text[0, : len(states["prompt"])] = states["prompt"]
    text[1, : len(states["negative"])] = states["negative"]
    s = 16 if config["out_channels"] == 48 else 8
    shape = (1, config["out_channels"], (f - 1) // 4 + 1, h // s, w // s)
    x = torch.randn(shape, generator=torch.Generator().manual_seed(a.seed))
    tensors = {"noise": x[0]}
    if a.forward:
        t = torch.tensor([900.0])
        if a.per_frame:
            tokens = shape[3] * shape[4] // 4
            t = torch.tensor([0.0] + [900.0] * (shape[2] - 1)).repeat_interleave(tokens)[None]
        tensors["velocity"] = m(x, t, text[:1], return_dict=False)[0][0]
        save(a.out, tensors, size=a.size)
        return
    sched = unipc(a.shift)
    sched.set_timesteps(a.steps)
    for i, t in enumerate(sched.timesteps):
        t0 = time.time()
        n = 2 if a.guidance > 1 else 1
        out = m(x.repeat(n, 1, 1, 1, 1), t[None].float().repeat(n), text[:n], return_dict=False)[0]
        v = out[:1]
        if i == 0:
            tensors["velocity"] = v[0].clone()
        if n == 2:
            v = out[1:] + a.guidance * (v - out[1:])
        x = sched.step(v, t, x, return_dict=False)[0]
        print(f"step {i + 1}/{a.steps} t={float(t)} {time.time() - t0:.1f}s", flush=True)
    tensors["latents"] = x[0]
    save(a.out, tensors, size=a.size, steps=a.steps, guidance=a.guidance, shift=a.shift, seed=a.seed)


def vae_real(a):
    z = load_file(a.latents)
    z = z["latents"] if "latents" in z else z["noise"]
    state = {k: v.float() for k, v in load_file(a.vae).items()}
    t0 = time.time()
    if a.wan22:
        import importlib.util

        spec = importlib.util.spec_from_file_location("vae2_2", a.wan22)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with torch.device("meta"):
            m = mod.WanVAE_(
                dim=160, dec_dim=256, z_dim=48, dim_mult=[1, 2, 4, 4], num_res_blocks=2, attn_scales=[],
                temperal_downsample=[False, True, True],
            ).eval()  # fmt: skip
        m.load_state_dict(state, assign=True)
        with open(a.config) as f:
            config = json.load(f)
        scale = [torch.tensor(config["latents_mean"]), 1.0 / torch.tensor(config["latents_std"])]
        frames = m.decode(z[None], scale).clamp(-1, 1)[0]
        back = m.encode(frames[None], scale)
        back = (back[0] if isinstance(back, tuple) else back)[0]
    else:
        from diffusers import AutoencoderKLWan
        from diffusers.loaders.single_file_utils import convert_wan_vae_to_diffusers

        m = AutoencoderKLWan().eval()
        m.load_state_dict(convert_wan_vae_to_diffusers(state))
        mean = torch.tensor(m.config.latents_mean)[:, None, None, None]
        std = torch.tensor(m.config.latents_std)[:, None, None, None]
        frames = m.decode((z * std + mean)[None], return_dict=False)[0][0]
        back = (m.encode(frames[None], return_dict=False)[0].mode()[0] - mean) / std
    save(a.out, {"decoded": frames, "encoded": back})
    print(f"{time.time() - t0:.1f}s")


def png(a):
    from PIL import Image

    os.makedirs(a.dir, exist_ok=True)
    x = load_file(a.out)["decoded"]
    x = ((x / 2 + 0.5).clamp(0, 1).permute(1, 2, 3, 0) * 255).round().byte().numpy()
    for i, f in enumerate(x):
        Image.fromarray(f).save(f"{a.dir}/frame_{i:04}.png")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(required=True)

    def command(name, run, *positional):
        c = sub.add_parser(name)
        for x in positional:
            c.add_argument(x)
        c.set_defaults(run=run)
        return c

    command("tiny", tiny, "out")
    command("names", names, "out", "headers")
    command("headers", headers, "out", "headers")
    command("text", text, "out", "encoder", "tokenizer", "prompt", "negative")
    c = command("dit", dit, "out", "text", "transformer", "config")
    c.add_argument("--size", required=True, help="WxHxFRAMES")
    c.add_argument("--steps", type=int, default=20)
    c.add_argument("--guidance", type=float, default=5.0)
    c.add_argument("--shift", type=float, default=3.0)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--forward", action="store_true", help="one forward pass at t = 900 only")
    c.add_argument("--per-frame", action="store_true", help="with --forward: t = 0 for the first frame")
    c.add_argument("--stream", action="store_true")
    c = command("vae", vae_real, "out", "vae", "latents")
    c.add_argument("--wan22", help="wan/modules/vae2_2.py of the original repository")
    c.add_argument("--config", help="config.json of the Wan 2.2 autoencoder")
    command("png", png, "out", "dir")
    a = p.parse_args()
    a.run(a)


if __name__ == "__main__":
    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    main()
