#!/usr/bin/env python3
"""Reference tensors for crates/rlx-moss-image.

    moss_image_dump_reference.py tiny OUT_DIR           fixtures of small random models
    moss_image_dump_reference.py ids  OUT TOKENIZER_DIR token ids of a few prompts
    moss_image_dump_reference.py text OUT TOKENIZER_DIR ENCODER.gguf PROMPT NEGATIVE
    moss_image_dump_reference.py dit  OUT TEXT TRANSFORMER.gguf [--size N] [--steps N] [--guidance X]
                                      [--lora FILE] [--refs FILE | --control FILE] [--until N]
    moss_image_dump_reference.py vae  OUT VAE (--latents DIT | --image FILE...)

The transformer, its noise schedule and the guidance are written out here after
pipeline_moss_image.py of OpenMOSS-Team/MOSS-Image-SFT (Apache-2.0), revision
f972bd4b4b9e3852133cc5da954d87bc32cd8fb9; reference pictures and control maps after ComfyUI's
comfy/ldm/moss_image/model.py, comfy/model_base.py and comfy_extras/nodes_moss_image.py. The text
encoder is transformers', the autoencoder and the Euler steps are diffusers'.

The tiny models have no stored weights: every value is a hash of the tensor's name and position
(`synth`), which the Rust tests repeat. The real-weight commands dequantize one layer at a time to
f32, so that the whole model runs exactly in a few GB.

Needs torch, diffusers >= 0.43, transformers >= 5.3, gguf, safetensors, pillow.
"""

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

MASK = (1 << 64) - 1


def synth(name, shape):
    """The weight `name`: reproducible in any language with 64-bit integers."""
    seed = 0xCBF29CE484222325
    for b in name.encode():
        seed = ((seed ^ b) * 0x100000001B3) & MASK
    n = int(np.prod(shape))
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + np.arange(1, n + 1, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    u = (z >> np.uint64(40)).astype(np.float64) / 2.0**23 - 1.0  # [-1, 1)
    if len(shape) >= 2:
        v = u * math.sqrt(3.0 / float(np.prod(shape[1:])))
    elif name.endswith(".bias"):
        v = 0.1 * u
    else:
        v = 1.0 + 0.2 * u
    return torch.from_numpy(v.astype(np.float32).reshape(shape))


def fill(module):
    state = {k: synth(k, tuple(v.shape)) for k, v in module.state_dict().items() if v.is_floating_point()}
    module.load_state_dict(state, strict=False)
    module.eval().requires_grad_(False)
    return {k: list(v.shape) for k, v in state.items()}


def save(path, tensors, **meta):
    tensors = {k: v.detach().contiguous().clone() for k, v in tensors.items()}
    save_file(tensors, path, metadata={k: v if isinstance(v, str) else json.dumps(v) for k, v in meta.items()})
    print("wrote", path, flush=True)


# The transformer


def rms_norm(x, weight):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * weight


def situ(hidden, gate):
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))


def rotate(x, rope):
    sin, cos = (torch.cat((t, t), -1).unsqueeze(-2) for t in rope.chunk(2, -1))
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


class Transformer:
    """`w(name)` gives a weight in f32, `w.has(name)` tells whether it is there."""

    def __init__(self, w, cfg):
        self.w, self.c = w, cfg
        self.heads, self.head = cfg["num_heads"], cfg["dim"] // cfg["num_heads"]
        n = self.head // 8
        self.bands = 1 / (cfg["rope_base"] ** (torch.arange(n, dtype=torch.float32) / n))

    def linear(self, name, x):
        bias = f"{name}.bias"
        return F.linear(x, self.w(f"{name}.weight"), self.w(bias) if self.w.has(bias) else None)

    def rope(self, at):
        phase = at.unsqueeze(-1) * self.bands
        return torch.cat((phase.sin(), phase.cos()), -2).flatten(-2).unsqueeze(0)

    @staticmethod
    def grid(r, f, h, w):
        """Positions (r, f, h, w), rows and columns counted from the middle."""
        y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        at = torch.stack((torch.full_like(y, r), torch.full_like(y, f), y, x), -1).flatten(0, 1).float()
        at[:, 2] -= (h - 1) / 2
        at[:, 3] -= (w - 1) / 2
        return at

    @staticmethod
    def line(n):
        at = torch.zeros(n, 4)
        at[:, 1] = torch.arange(n)
        return at

    def attention(self, p, q, k, v, rope, more=None):
        q, k, v = (t.unflatten(-1, (self.heads, -1)) for t in (q, k, v))
        q = rotate(rms_norm(q, self.w(f"{p}.q_norm.weight")), rope)
        k = rotate(rms_norm(k, self.w(f"{p}.k_norm.weight")), rope)
        own = (k, v)
        if more is not None:
            k, v = torch.cat((k, more[0]), 1), torch.cat((v, more[1]), 1)
        y = F.scaled_dot_product_attention(*(t.transpose(1, 2) for t in (q, k, v)))
        return y.transpose(1, 2).flatten(2), own

    def text(self, states):
        """The refined text tokens [1, S, dim] of hidden states [S, text_dim]."""
        x = self.linear("text_embedder.proj", states[None])
        rope = self.rope(self.line(len(states)))
        for i in range(2):
            p = f"text_embedder.blocks.{i}"
            q, k, v = self.linear(f"{p}.qkv", rms_norm(x, self.w(f"{p}.norm1.weight"))).chunk(3, -1)
            x = x + self.linear(f"{p}.proj", self.attention(p, q, k, v, rope)[0])
            y = rms_norm(x, self.w(f"{p}.norm2.weight"))
            x = x + self.linear(f"{p}.ffn_down", situ(self.linear(f"{p}.ffn_up", y), self.linear(f"{p}.ffn_gate", y)))
        return x

    def time(self, sigma):
        half = self.c["freq_dim"] // 2
        freq = 10000 ** (-torch.arange(half, dtype=torch.float64) / half)
        phase = (torch.tensor([sigma], dtype=torch.float32) * 1000).double()[:, None] * freq
        t = torch.cat((phase.cos(), phase.sin()), -1).float()
        t = self.linear("time_embedding.2", F.silu(self.linear("time_embedding.0", t)))
        return t, self.linear("shared_block_modulation", t).view(1, 6, -1)

    def block(self, p, x, rope, mod, more=None):
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = (m[:, None] for m in mod.unbind(1))
        y = rms_norm(x, self.w(f"{p}.norm1.weight")) * (1 + scale_a) + shift_a
        q, k, v = (self.linear(f"{p}.proj.{n}", y) for n in "qkv")
        y, own = self.attention(p, q, k, v, rope, more)
        x = x + self.linear(f"{p}.proj.o", y) * gate_a
        y = rms_norm(x, self.w(f"{p}.norm2.weight")) * (1 + scale_f) + shift_f
        hidden, gate = self.linear(f"{p}.proj.ffn_up_gate", y).chunk(2, -1)
        return x + self.linear(f"{p}.proj.ffn_down", situ(hidden, gate)) * gate_f, own

    def tokens(self, x):
        """Latents [C, H, W], followed by zeros if the input layer takes more channels."""
        wide = self.w("video_embedder.weight").shape[1]
        x = F.pad(x, (0, 0, 0, 0, 0, wide - x.shape[0]))
        return self.linear("video_embedder", x.flatten(1).T[None])

    def references(self, refs):
        """Every block's keys and values of the references, which see only each other at t = 0."""
        x = torch.cat([self.tokens(r) for r in refs], 1)
        rope = self.rope(torch.cat([self.grid(i + 1, 0, *r.shape[1:]) for i, r in enumerate(refs)]))
        mod, out = self.time(0.0)[1], []
        for i in range(self.c["num_layers"]):
            x, own = self.block(f"layers.{i}", x, rope, mod)
            out.append(own)
            if hasattr(self.w, "forget"):
                self.w.forget()
        return out

    def velocity(self, x, sigma, branches, refs=None):
        """One prediction per branch (text tokens, blocks left out). Layer by layer over all
        branches, so that each layer is dequantized once."""
        _, h, w = x.shape
        t, mod = self.time(sigma)
        ropes = [self.rope(torch.cat((self.grid(0, s.shape[1], h, w), self.line(s.shape[1])))) for s, _ in branches]
        image = self.tokens(x)
        xs = [torch.cat((image, s), 1) for s, _ in branches]
        for i in range(self.c["num_layers"]):
            for b, (_, skip) in enumerate(branches):
                if i not in skip:
                    xs[b] = self.block(f"layers.{i}", xs[b], ropes[b], mod, refs and refs[i])[0]
            if hasattr(self.w, "forget"):
                self.w.forget()
        shift, scale = self.linear("video_head_modulation", t).view(1, 2, -1).unbind(1)
        norm = self.w("final_norm_video.weight")
        out = []
        for y in xs:
            y = rms_norm(y[:, : h * w], norm) * (1 + scale[:, None]) + shift[:, None]
            out.append(self.linear("final_linear_video", y)[0].T.reshape(-1, h, w))
        return out


class Weights(dict):
    def __call__(self, name):
        return self[name]

    has = dict.__contains__


def with_lora(w, path, strength=1.0):
    """The weights with an adapter merged into them."""
    lora = load_file(path)
    with safe_open(path, "pt") as f:
        conf = json.loads((f.metadata() or {}).get("adapter_config", "{}")).get("modules", {})
    pairs, other = {}, {}
    for k, v in lora.items():
        for side in ("A", "B"):
            for end in (f".lora_{side}.weight", f".lora_{side}"):
                if k.endswith(end):
                    pairs.setdefault(k[: -len(end)], {})[side] = v.float()
                    break
            else:
                continue
            break
        else:
            other[k] = v.float()
    assert set(other) <= {"video_embedder.weight", "video_embedder.bias"}, sorted(other)

    def merged(name):
        if name in other:
            return other[name]
        layer = name.removesuffix(".weight")
        v, pair = w(name), pairs.get(layer)
        if pair is not None and name.endswith(".weight"):
            a, b = pair["A"], pair["B"]
            rank = a.shape[0]
            v = v + strength * conf.get(layer, {}).get("alpha", rank) / rank * (b @ a)
        return v

    class Merged:
        has = staticmethod(w.has)
        forget = staticmethod(getattr(w, "forget", lambda: None))

        def __call__(self, name):
            return merged(name)

    return Merged()


# Schedule and guidance


def sigmas(steps, shift=5.0, training_shift=1.0, total=1000):
    def grid(count, shift):
        values = torch.linspace(1, shift / (total + shift - 1), count)
        return shift * values / (1 + (shift - 1) * values)

    s, training = grid(steps, shift), grid(total, training_shift).flip(0)
    upper = torch.searchsorted(training, s).clamp(max=total - 1)
    lower = (upper - 1).clamp(min=0)
    nearest = torch.where((s - training[lower]).abs() <= (training[upper] - s).abs(), lower, upper)
    return torch.unique_consecutive(training[nearest])


def scheduler(steps, **k):
    from diffusers import FlowMatchEulerDiscreteScheduler

    sched = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0)
    sched.set_timesteps(sigmas=sigmas(steps, **k).tolist())
    return sched


def levels(start, end, shift=5.0):
    """ModelSamplingDiscreteFlow.percent_to_sigma of ComfyUI."""

    def at(p):
        t = 1.0 - p
        return math.inf if p <= 0 else 0.0 if p >= 1 else shift * t / (1 + (shift - 1) * t)

    return at(start), at(end)


def denoise(model, z, steps, positive, negative, guidance=3.0, negative_skip=(), skip=(), skip_scale=0.0,
            skip_range=(0.0, 1.0), refs=None, control=None, control_range=(0.0, 1.0), until=None, each=None):
    sched = scheduler(steps)
    n = len(sched.timesteps)
    top, bottom = levels(*control_range)
    for i, t in enumerate(sched.timesteps):
        t0, sigma = time.time(), sched.sigmas[i].item()
        x = torch.cat((z, control)) if control is not None and bottom <= sigma <= top else z
        active = skip_range[0] <= i / n < skip_range[1]
        branches = [(positive, ())]
        if guidance != 1.0:
            branches.append((negative, negative_skip if active else ()))
        slg = bool(skip) and skip_scale > 0 and active
        if slg:
            branches.append((positive, skip))
        out = model.velocity(x, sigma, branches, refs)
        v = out[0]
        if guidance != 1.0:
            v = out[1] + guidance * (out[0] - out[1])
        if slg:
            v = (out[-1] if guidance == 1.0 else v) + skip_scale * (out[0] - out[-1])
        z = sched.step(v[None], t, z[None], return_dict=False)[0][0]
        if each:
            each(i, out, z, time.time() - t0)
        if until and i + 1 == until:
            break
    return z


def to_pixels(rgb):
    from diffusers.image_processor import VaeImageProcessor

    image = VaeImageProcessor(vae_scale_factor=16).postprocess(rgb.clamp(-1, 1)[None], output_type="np")[0]
    return torch.from_numpy((image * 255).round().astype("uint8"))


def decode(net, z):
    z = z[None]
    eps = net.config.batch_norm_eps
    z = z * (net.bn.running_var + eps).sqrt().view(1, -1, 1, 1) + net.bn.running_mean.view(1, -1, 1, 1)
    b, c, h, w = z.shape
    z = z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, 2 * h, 2 * w)
    return net.decode(z).sample[0]


def encode(net, rgb):
    """The mean, in patches of 2 x 2 and normalized, as ComfyUI's FLUX.2 autoencoder."""
    z = net.encode(rgb[None]).latent_dist.mean
    b, c, h, w = z.shape
    z = z.reshape(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(b, 4 * c, h // 2, w // 2)
    eps = net.config.batch_norm_eps
    return ((z - net.bn.running_mean.view(1, -1, 1, 1)) / (net.bn.running_var.view(1, -1, 1, 1) + eps).sqrt())[0]


# Tiny models

DIT = dict(dim=96, ffn_dim=128, num_heads=4, num_layers=3, text_dim=64, freq_dim=32, latent_channels=16, rope_base=10000.0)
TEXT = dict(
    vocab_size=300, hidden_size=64, intermediate_size=96, num_hidden_layers=3, num_attention_heads=2,
    num_key_value_heads=1, head_dim=32, max_position_embeddings=512, rms_norm_eps=1e-6, hidden_act="silu",
    layer_types=["linear_attention", "full_attention", "linear_attention"], linear_conv_kernel_dim=4,
    linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4,
    attention_bias=False, tie_word_embeddings=False,
    rope_parameters=dict(rope_type="default", rope_theta=10000000.0, partial_rotary_factor=0.25,
                         mrope_section=[2, 1, 1], mrope_interleaved=True),
)
VAE = dict(
    in_channels=3, out_channels=3, latent_channels=4, layers_per_block=1, norm_num_groups=4,
    block_out_channels=[8, 12, 16, 16], decoder_block_out_channels=[4, 8, 12, 12],
    down_block_types=["DownEncoderBlock2D"] * 4, up_block_types=["UpDecoderBlock2D"] * 4, act_fn="silu",
    mid_block_add_attention=True, use_quant_conv=True, use_post_quant_conv=True, patch_size=[2, 2],
    batch_norm_eps=1e-4,
)


def dit_shapes(c):
    d, f, out = c["dim"], c["ffn_dim"], {}

    def add(name, rows, cols, bias):
        out[f"{name}.weight"] = [rows, cols]
        if bias:
            out[f"{name}.bias"] = [rows]

    def norms(p):
        for n, size in [("norm1", d), ("norm2", d), ("q_norm", d // c["num_heads"]), ("k_norm", d // c["num_heads"])]:
            out[f"{p}.{n}.weight"] = [size]

    add("video_embedder", d, c["latent_channels"], True)
    add("text_embedder.proj", d, c["text_dim"], True)
    for i in range(2):
        p = f"text_embedder.blocks.{i}"
        norms(p)
        for n, rows, cols in [("qkv", 3 * d, d), ("proj", d, d), ("ffn_gate", f, d), ("ffn_up", f, d), ("ffn_down", d, f)]:
            add(f"{p}.{n}", rows, cols, True)
    add("time_embedding.0", d, c["freq_dim"], True)
    add("time_embedding.2", d, d, True)
    add("shared_block_modulation", 6 * d, d, True)
    add("video_head_modulation", 2 * d, d, True)
    for i in range(c["num_layers"]):
        p = f"layers.{i}"
        norms(p)
        for n, rows, cols in [(n, d, d) for n in "qkvo"] + [("ffn_up_gate", 2 * f, d), ("ffn_down", d, f)]:
            add(f"{p}.proj.{n}", rows, cols, False)
    out["final_norm_video.weight"] = [d]
    add("final_linear_video", c["latent_channels"], d, False)
    out["rope.bands"] = [d // c["num_heads"] // 8]
    return out


def lora_shapes(shapes, c, control):
    """The layers and names of the published adapters."""
    out, end = {}, ".weight" if control else ""
    for k, s in shapes.items():
        layer = k.removesuffix(".weight")
        if len(s) == 2 and (layer.startswith("layers.") or control and layer.startswith("text_embedder.blocks.")):
            out[f"{layer}.lora_A{end}"], out[f"{layer}.lora_B{end}"] = [4, s[1]], [s[0], 4]
    if control:
        out["video_embedder.weight"] = [c["dim"], 3 * c["latent_channels"]]
        out["video_embedder.bias"] = [c["dim"]]
    return out


@torch.no_grad()
def tiny(args):
    from diffusers import AutoencoderKLFlux2
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

    g = torch.Generator().manual_seed(7)
    rand = lambda *s: torch.randn(*s, generator=g)

    # Text encoder. The first two prompts are "fox" and "" for the tokenizer of the Rust tests.
    net = Qwen3_5TextModel(Qwen3_5TextConfig(**TEXT, attn_implementation="eager"))
    shapes = fill(net)
    prompts = [[5, 9, 250, 11, 7, 8], [5, 9, 11, 7, 8], torch.randint(0, 300, (41,), generator=g).tolist()]
    states, out = [], {}
    for i, row in enumerate(prompts):
        h = net(input_ids=torch.tensor([row]), use_cache=False).last_hidden_state[0]
        states.append(h)
        out[f"ids.{i}"], out[f"hidden.{i}"] = torch.tensor(row, dtype=torch.int32), h
    save(f"{args.out}/text.safetensors", out, config={"text_config": TEXT}, shapes=shapes)

    # Transformer
    shapes = dit_shapes(DIT)
    w = Weights({k: synth(k, s) for k, s in shapes.items()})
    model = Transformer(w, DIT)
    out, x = {}, rand(16, 4, 6)
    tokens = [model.text(s) for s in states]
    out["x"] = x
    for i, t in enumerate(tokens):
        out[f"tokens.{i}"] = t[0]
    cases = [(tokens[0], ()), (tokens[2], ()), (tokens[1], (1,)), (tokens[0], (0, 2))]
    for i, y in enumerate(model.velocity(x, 0.7, cases)):
        out[f"y.{i}"] = y
    out["x.top"] = rand(16, 3, 1)
    out["y.top"] = model.velocity(out["x.top"], 1.0, cases[:1])[0]

    loras = {}
    for name, control in [("edit", False), ("control", True)]:
        ls = loras[name] = lora_shapes(shapes, DIT, control)
        path = f"{args.out}/{name}.tmp"
        modules = {k.split(".lora_A")[0]: {"alpha": 2.0} for k in ls if ".lora_A" in k}
        save_file({k: synth(k, s) for k, s in ls.items()}, path,
                  metadata={"adapter_config": json.dumps({"modules": modules})})
    edit = Transformer(with_lora(w, f"{args.out}/edit.tmp"), DIT)
    refs = [rand(16, 2, 3), rand(16, 3, 2)]
    out["ref.0"], out["ref.1"] = refs
    for i, own in enumerate(edit.references(refs)):
        out[f"ref.k.{i}"], out[f"ref.v.{i}"] = own[0][0].flatten(1), own[1][0].flatten(1)
    kv = edit.references(refs)
    out["y.edit"] = edit.velocity(x, 0.7, [(edit.text(states[0]), ())], kv)[0]
    ctl = Transformer(with_lora(w, f"{args.out}/control.tmp", 0.5), DIT)
    out["maps"] = rand(32, 4, 6)
    text = ctl.text(states[0])
    out["tokens.control"] = text[0]
    out["y.control"] = ctl.velocity(torch.cat((x, out["maps"])), 0.7, [(text, ())])[0]
    out["y.uncontrolled"] = ctl.velocity(x, 0.7, [(text, ())])[0]
    save(f"{args.out}/transformer.safetensors", out, config=DIT, shapes=shapes, loras=loras)

    # Autoencoders: the narrow decoder of MOSS-Image, and the published one
    out = {"z": rand(16, 3, 2), "rgb": rand(3, 48, 32).clamp(-1, 1)}
    for name, conf in [("small", VAE), ("full", {k: v for k, v in VAE.items() if k != "decoder_block_out_channels"})]:
        net = AutoencoderKLFlux2(**conf)
        all_shapes = fill(net)
        out[f"{name}.decoded"], out[f"{name}.encoded"] = decode(net, out["z"]), encode(net, out["rgb"])
        if name == "small":
            small, vae_shapes = net, all_shapes
        else:
            full_shapes = all_shapes
    save(f"{args.out}/vae.safetensors", out, config=VAE, shapes=vae_shapes, full_shapes=full_shapes)

    # Schedule and whole runs
    out = {}
    for steps in (1, 2, 4, 30, 50, 999):
        out[f"sigmas.{steps}"] = scheduler(steps).sigmas
    out["sigmas.shift3"] = scheduler(20, shift=3.0, training_shift=2.0).sigmas
    out["levels"] = torch.tensor([*levels(0.25, 0.6)], dtype=torch.float32)
    noise = torch.randn(1, 16, 4, 6, generator=torch.Generator().manual_seed(42))[0]
    pos, neg, long = tokens
    picture = torch.randint(0, 256, (32, 48, 3), generator=g).to(torch.uint8)
    color = torch.randint(0, 256, (64, 96, 3), generator=g).to(torch.uint8)
    out["picture"], out["color"] = picture, color
    rgb = lambda p: (p.float() / 255.0 * 2.0 - 1.0).permute(2, 0, 1)
    runs = {
        "plain": (model, pos, neg, dict(guidance=3.0, negative_skip=(1,))),
        "unguided": (model, pos, neg, dict(guidance=1.0)),
        "skip": (model, pos, neg, dict(guidance=2.0, negative_skip=(1,), skip=(0, 2), skip_scale=1.5, skip_range=(0.25, 0.75))),
        "skip_only": (model, pos, neg, dict(guidance=1.0, skip=(0,), skip_scale=2.0)),
        "long": (model, long, neg, dict(guidance=3.0)),
        "edit": (edit, edit.text(states[0]), edit.text(states[1]),
                 dict(guidance=3.0, negative_skip=(1,), refs=edit.references([encode(small, rgb(picture))]))),
    }
    ctl = Transformer(with_lora(w, f"{args.out}/control.tmp"), DIT)
    seen = encode(small, rgb(color)) * 0.8
    runs["control"] = (ctl, ctl.text(states[0]), ctl.text(states[1]),
                       dict(guidance=3.0, negative_skip=(1,), control=torch.cat((seen, torch.zeros_like(seen))),
                            control_range=(0.0, 0.6)))
    for name, (m, p, n, k) in runs.items():
        z = denoise(m, noise, 4, p, n, **k)
        out[f"{name}.latents"], out[f"{name}.image"] = z, to_pixels(decode(small, z))
    save(f"{args.out}/pipeline.safetensors", out)


# Real weights


class Gguf:
    """Tensors of a GGUF in f32, read when asked for and kept until `forget`."""

    def __init__(self, path):
        import gguf

        self.gguf = gguf
        self.pool = ThreadPoolExecutor(6)
        self.t = {t.name: t for t in gguf.GGUFReader(path).tensors}
        self.kept = {}

    def has(self, name):
        return name in self.t

    def shape(self, name):
        return [int(d) for d in reversed(self.t[name].shape)]

    def forget(self):
        self.kept.clear()

    def __call__(self, name, rows=None):
        if rows is None and name in self.kept:
            return self.kept[name]
        v = self.read(name, rows)
        if rows is None:
            self.kept[name] = v
        return v

    def read(self, name, rows):
        t = self.t[name]
        kind = self.gguf.GGMLQuantizationType
        raw = np.asarray(t.data)
        shape = [int(d) for d in reversed(t.shape)]
        if rows is not None:
            raw = raw[rows]
            shape[0] = len(rows)
        if t.tensor_type == kind.F32:
            v = np.array(raw, dtype=np.float32)
        elif t.tensor_type == kind.BF16:
            u = np.ascontiguousarray(raw).view(np.uint16).astype(np.uint32) << 16
            v = u.view(np.float32)
        else:
            # What gguf.quants.dequantize calls, on larger pieces and in threads.
            codec = self.gguf.quants._type_traits[t.tensor_type]
            codec.init_grid()
            blocks = raw.reshape(-1, codec.type_size)
            pieces = [blocks[i : i + 16384] for i in range(0, len(blocks), 16384)]
            v = np.concatenate(list(self.pool.map(codec.dequantize_blocks, pieces))).astype(np.float32)
        return torch.from_numpy(np.ascontiguousarray(v).reshape(shape).copy())


class Comfy:
    """A transformer file of ComfyUI in f32: bf16, or int8 with inputs turned by Hadamard matrices."""

    def __init__(self, path):
        from safetensors import safe_open

        self.file = safe_open(path, "pt")
        self.t = set(self.file.keys())

    def has(self, name):
        return name in self.t

    def forget(self):
        pass

    def shape(self, name):
        return self(name).shape

    def __call__(self, name):
        layer = name.removesuffix(".weight")
        if name not in self.t and layer.rpartition(".")[2] in ("q", "k", "v"):
            layer, _, part = layer.rpartition(".")
            return self(f"{layer}.qkv.weight").chunk(3)["qkv".index(part)]
        v = self.file.get_tensor(name)
        if v.dtype != torch.int8:
            return v.float()
        conf = json.loads(bytes(self.file.get_tensor(f"{layer}.comfy_quant").tolist()))
        v = v.float() * self.file.get_tensor(f"{layer}.weight_scale").float()
        if conf.get("convrot"):
            # comfy_kitchen/tensor/int8_utils.py: _build_hadamard and _rotate_weight
            size = conf["convrot_groupsize"]
            h4 = torch.tensor([[1.0, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]])
            h = h4
            while len(h) < size:
                h = torch.kron(h, h4)
            v = (v.reshape(len(v), -1, size) @ (h / size**0.5).T).flatten(1)
        return v


PROMPTS = [
    "",
    "A red fox in the snow",
    "一只猫坐在窗台上，阳光明媚。",
    "  two  spaces\n\nand\ttabs, 12345 digits  \n",
    "İstanbul e" + chr(0x301) + " " + chr(0x1F98A) + " ﬁ <|im_end|> <think>",
    chr(0x1F) + chr(0x3000) + "edges" + chr(0x85) + chr(0x1C),
    "word " * 5000,
]


def tokenize(directory, prompt):
    """As MOSSImagePipeline.encode_prompt."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(directory)
    text = tok.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    return tok(text, truncation=True, max_length=4096).input_ids


def ids(args):
    out = {f"ids.{i}": torch.tensor(tokenize(args.tokenizer, p), dtype=torch.int32) for i, p in enumerate(PROMPTS)}
    save(args.out, out, prompts=PROMPTS)


def untiled(v, keys):
    """A GGUF has value head i next to key head i % keys; transformers has it next to i // ratio."""
    n = len(v)
    ratio = n // keys
    return v[torch.tensor([(j % ratio) * keys + j // ratio for j in range(n)])]


@torch.no_grad()
def text(args):
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5RMSNorm, Qwen3_5TextRotaryEmbedding

    rows = [tokenize(args.tokenizer, p) for p in (args.prompt, args.negative)]
    src = Gguf(args.encoder)
    n_layers = 1 + max(int(k.split(".")[1]) for k in src.t if k.startswith("blk."))
    ff, hidden = (int(d) for d in src.t["blk.0.ffn_gate.weight"].shape[::-1])
    kinds = ["linear_attention" if src.has(f"blk.{i}.ssm_a") else "full_attention" for i in range(n_layers)]
    cfg = Qwen3_5TextConfig(
        vocab_size=int(src.t["token_embd.weight"].shape[1]), hidden_size=hidden, intermediate_size=ff,
        num_hidden_layers=n_layers, num_attention_heads=16, num_key_value_heads=4, head_dim=256, layer_types=kinds,
        linear_num_key_heads=16, linear_num_value_heads=32, rms_norm_eps=1e-6, attn_implementation="eager",
        rope_parameters=dict(TEXT["rope_parameters"], mrope_section=[11, 11, 10]),
    )
    common = {"mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down",
              "input_layernorm": "attn_norm", "post_attention_layernorm": "post_attention_norm"}
    full = {f"self_attn.{a}": b for a, b in [("q_proj", "attn_q"), ("k_proj", "attn_k"), ("v_proj", "attn_v"),
            ("o_proj", "attn_output"), ("q_norm", "attn_q_norm"), ("k_norm", "attn_k_norm")]}
    hd, keys = 128, 16

    def heads(v, cols=False):
        """The value heads in the order of transformers, along the rows or the columns."""
        v = v.T if cols else v
        size = v.shape[0] // 32
        v = untiled(v.reshape(32, size, *v.shape[1:]), keys).flatten(0, 1)
        return v.T if cols else v

    def state(i):
        b = f"blk.{i}"
        get = lambda n: src(f"{b}.{n}")
        out = {f"{k}.weight": get(f"{v}.weight") for k, v in (common | (full if kinds[i] == "full_attention" else {})).items()}
        for k in out:
            if "norm" in k:
                out[k] = out[k] - 1.0
        if kinds[i] == "linear_attention":
            p, split = "linear_attn", 2 * keys * hd
            qkv, conv = get("attn_qkv.weight"), get("ssm_conv1d.weight")
            out |= {
                f"{p}.in_proj_qkv.weight": torch.cat((qkv[:split], heads(qkv[split:]))),
                f"{p}.conv1d.weight": torch.cat((conv[:split], heads(conv[split:])))[:, None],
                f"{p}.in_proj_z.weight": heads(get("attn_gate.weight")),
                f"{p}.in_proj_a.weight": heads(get("ssm_alpha.weight")),
                f"{p}.in_proj_b.weight": heads(get("ssm_beta.weight")),
                f"{p}.dt_bias": heads(get("ssm_dt.bias")),
                f"{p}.A_log": torch.log(-heads(get("ssm_a"))),
                f"{p}.norm.weight": get("ssm_norm.weight"),
                f"{p}.out_proj.weight": heads(get("ssm_out.weight"), cols=True),
            }
        return out

    layers = {k: Qwen3_5DecoderLayer(cfg, kinds.index(k)).eval() for k in dict.fromkeys(kinds)}
    xs = [src("token_embd.weight", row)[None] for row in rows]
    ropes = [Qwen3_5TextRotaryEmbedding(cfg)(x, torch.arange(x.shape[1])[None, None]) for x in xs]
    t0 = time.time()
    for i, kind in enumerate(kinds):
        layers[kind].load_state_dict(state(i))
        src.forget()
        for j, x in enumerate(xs):
            n = x.shape[1]
            mask = None if kind == "linear_attention" else torch.full((n, n), float("-inf")).triu(1)[None, None]
            xs[j] = layers[kind](x, position_embeddings=ropes[j], attention_mask=mask)
        print(f"layer {i} {time.time() - t0:.1f} s", flush=True)
    norm = Qwen3_5RMSNorm(hidden)
    norm.weight.data = src("output_norm.weight") - 1.0
    out = {}
    for i, (row, x) in enumerate(zip(rows, xs)):
        out[f"ids.{i}"], out[f"hidden.{i}"] = torch.tensor(row, dtype=torch.int32), norm(x)[0]
    save(args.out, out, prompts=[args.prompt, args.negative])


@torch.no_grad()
def dit(args):
    """A denoising run from seed 42; the first step's predictions are kept too."""
    texts = load_file(args.text)
    w = Gguf(args.transformer) if args.transformer.endswith(".gguf") else Comfy(args.transformer)
    side = lambda name, i: w.shape(name)[i]
    dim = side("final_norm_video.weight", 0)
    cfg = dict(
        dim=dim, ffn_dim=side("layers.0.proj.ffn_down.weight", 1), freq_dim=side("time_embedding.0.weight", 1),
        latent_channels=side("final_linear_video.weight", 0), num_heads=dim // side("layers.0.q_norm.weight", 0),
        num_layers=1 + max(int(k.split(".")[1]) for k in w.t if k.startswith("layers.")), rope_base=10000.0,
    )
    model = Transformer(with_lora(w, args.lora) if args.lora else w, cfg)
    pos, neg = (model.text(texts[f"hidden.{i}"]) for i in range(2))
    w.forget()
    n = args.size // 16
    noise = torch.randn(1, cfg["latent_channels"], n, n, generator=torch.Generator().manual_seed(42))[0]
    out = {"noise": noise, "tokens.0": pos[0], "tokens.1": neg[0]}
    k = {}
    if args.refs:
        images = load_file(args.refs)
        k["refs"] = model.references([images[key] for key in sorted(images) if key.startswith("encoded.")])
        w.forget()
        for i in (0, cfg["num_layers"] - 1):
            out[f"ref.k.{i}"], out[f"ref.v.{i}"] = (t[0].flatten(1) for t in k["refs"][i])
    if args.control:
        images = load_file(args.control)
        k["control"] = torch.cat((images["encoded.0"], images["encoded.1"]))
    meta = dict(steps=args.steps, guidance=args.guidance, until=args.until or args.steps)

    def each(i, predictions, z, seconds):
        print(f"step {i + 1} {seconds:.1f} s", flush=True)
        if i == 0:
            out.update({f"velocity.{b}": v for b, v in enumerate(predictions)})
        out[f"latents.{i + 1}"] = z

    denoise(model, noise, args.steps, pos, neg, args.guidance, (22,), until=args.until, each=each, **k)
    save(args.out, out, **meta)


def ldm_vae(path, config):
    """An autoencoder file of ComfyUI with the names of diffusers."""
    from diffusers.loaders.single_file_utils import convert_ldm_vae_checkpoint

    raw = load_file(path)
    names = {k: k.removeprefix("decoder.").removeprefix("encoder.") if "quant_conv" in k else k for k in raw}
    out = convert_ldm_vae_checkpoint({names[k]: v for k, v in raw.items()}, config)
    return out | {k: v for k, v in raw.items() if k.startswith("bn.")}


@torch.no_grad()
def vae(args):
    from diffusers import AutoencoderKLFlux2
    from PIL import Image

    if args.vae.endswith(".safetensors"):
        net = AutoencoderKLFlux2()
        net.load_state_dict(ldm_vae(args.vae, net.config))
        net = net.float()
    else:
        net = AutoencoderKLFlux2.from_pretrained(args.vae).float()
    out = {}
    if args.latents:
        run = load_file(args.latents)
        last = max(int(k.split(".")[1]) for k in run if k.startswith("latents."))
        z = run[f"latents.{last}"]
        rgb = decode(net, z)
        out = {"latents": z, "rgb": rgb, "pixels": to_pixels(rgb), "encoded": encode(net, rgb.clamp(-1, 1))}
        Image.fromarray(out["pixels"].numpy()).save(args.out + ".png")
    for i, path in enumerate(args.image or []):
        p = torch.from_numpy(np.array(Image.open(path).convert("RGB")))
        out[f"encoded.{i}"] = encode(net, (p.float() / 255.0 * 2.0 - 1.0).permute(2, 0, 1))
    save(args.out, out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for f, names in [(tiny, "out"), (ids, "out tokenizer"), (text, "out tokenizer encoder prompt negative"),
                     (dit, "out text transformer"), (vae, "out vae")]:
        s = sub.add_parser(f.__name__)
        s.set_defaults(run=f)
        for n in names.split():
            s.add_argument(n)
        if f is dit:
            s.add_argument("--size", type=int, default=256)
            s.add_argument("--steps", type=int, default=8)
            s.add_argument("--until", type=int)
            s.add_argument("--guidance", type=float, default=3.0)
            for n in ("--lora", "--refs", "--control"):
                s.add_argument(n)
        if f is vae:
            s.add_argument("--latents")
            s.add_argument("--image", nargs="+")
    args = p.parse_args()
    torch.manual_seed(0)
    args.run(args)


if __name__ == "__main__":
    main()
