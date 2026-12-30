#!/usr/bin/env python3
"""Reference tensors for crates/rlx-krea2, from diffusers and transformers.

    krea2_dump_reference.py tiny OUT_DIR             fixtures of small random models
    krea2_dump_reference.py ids  OUT TOKENIZER.json  token ids of a few prompts
    krea2_dump_reference.py text OUT TOKENIZER.json ENCODER.gguf PROMPT
                                 [--mmproj FILE --vae DIR --image FILE...]
    krea2_dump_reference.py dit  OUT TEXT TRANSFORMER [--width N] [--height N] [--steps N]
                                 [--schedule raw] [--negative TEXT --guidance X]
                                 [--lora FILE [--lora-strength X]]
    krea2_dump_reference.py vae  OUT DIT VAE_DIR

The tiny models have no stored weights: every value is a hash of the tensor's name and position
(`synth`), which the Rust tests repeat. The real-weight commands dequantize one layer at a time to
f32, so that the whole model runs exactly in a few GB. TRANSFORMER is a .gguf.

Reference pictures are not in diffusers. `see`, `encode_reference` and `forward` repeat what the
pipeline ostris/Krea2OstrisEdit (Apache-2.0) does with them, but for the latent picture: that is
the mean, as in ostris/ComfyUI-Krea2-Ostris-Edit (MIT), and not a sample.

Needs torch, torchvision, diffusers >= 0.43, transformers >= 5.10, tokenizers, gguf, safetensors,
pillow.
"""

import argparse
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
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
    state = {k: synth(k, tuple(v.shape)) for k, v in module.state_dict().items()}
    module.load_state_dict(state)
    module.eval().requires_grad_(False)
    return {k: list(v.shape) for k, v in state.items()}


def save(path, tensors, **meta):
    tensors = {k: v.detach().contiguous().clone() for k, v in tensors.items()}
    save_file(tensors, path, metadata={k: v if isinstance(v, str) else json.dumps(v) for k, v in meta.items()})
    print("wrote", path)


PREFIX = (
    "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, "
    "spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n"
)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"
IMAGE = "<|image_pad|>"
TAPS = (2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35)
SCHEDULER = dict(
    base_image_seq_len=256,
    base_shift=0.5,
    max_image_seq_len=6400,
    max_shift=1.15,
    num_train_timesteps=1000,
    shift=1.0,
    time_shift_type="exponential",
    use_dynamic_shifting=True,
)

DIT = dict(
    in_channels=16,
    num_layers=3,
    attention_head_dim=16,
    num_attention_heads=4,
    num_key_value_heads=2,
    intermediate_size=96,
    timestep_embed_dim=32,
    text_hidden_dim=64,
    num_text_layers=3,
    text_num_attention_heads=4,
    text_num_key_value_heads=2,
    text_intermediate_size=96,
    num_layerwise_text_blocks=2,
    num_refiner_text_blocks=2,
    axes_dims_rope=(4, 6, 6),
    rope_theta=1000.0,
    norm_eps=1e-5,
)
VISION = dict(
    deepstack_visual_indexes=[0, 2],
    depth=4,
    hidden_act="gelu_pytorch_tanh",
    hidden_size=32,
    in_channels=3,
    intermediate_size=48,
    num_heads=2,
    num_position_embeddings=36,
    out_hidden_size=64,
    patch_size=16,
    spatial_merge_size=2,
    temporal_patch_size=2,
)
TEXT = dict(
    vocab_size=64,
    hidden_size=64,
    intermediate_size=96,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=32,
    max_position_embeddings=4096,
    rms_norm_eps=1e-6,
    hidden_act="silu",
    attention_bias=False,
    rope_theta=5000000.0,
)
MROPE = dict(mrope_interleaved=True, mrope_section=[6, 5, 5], rope_type="default")
VAE = dict(
    base_dim=4,
    z_dim=4,
    dim_mult=[1, 2, 4, 4],
    num_res_blocks=1,
    attn_scales=[],
    temperal_downsample=[False, True, True],
    latents_mean=[0.5, -0.25, 0.125, 1.0],
    latents_std=[1.5, 2.0, 0.75, 1.25],
)
SPECIAL = ["<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", IMAGE, "<|video_pad|>"]
WORDS = (
    "? system user assistant Describe the image by detailing color, shape, size, texture, quantity, text, spatial "
    "relationships of objects and background: a red fox in snow blur Picture 1: 2:"
).split()


def tiny_tokenizer(path):
    """Words between blanks, and the special tokens of Qwen."""
    from tokenizers import AddedToken, Regex, Tokenizer, models, pre_tokenizers

    vocab = {w: i for i, w in enumerate(WORDS)}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="?"))
    tok.pre_tokenizer = pre_tokenizers.Split(Regex(r"\s+"), "removed")
    tok.add_special_tokens([AddedToken(t, special=True, normalized=False) for t in SPECIAL])
    tok.save(path)
    return tok


def processor(tokenizer_file, template=None):
    from transformers import PreTrainedTokenizerFast, Qwen2VLImageProcessor, Qwen3VLProcessor, Qwen3VLVideoProcessor

    tok = PreTrainedTokenizerFast(tokenizer_file=tokenizer_file, pad_token="<|im_end|>")
    for name, token in [("image_token", IMAGE), ("video_token", "<|video_pad|>"),
                        ("vision_start_token", "<|vision_start|>"), ("vision_end_token", "<|vision_end|>")]:
        setattr(tok, name, token)
        setattr(tok, f"{name}_id", tok.convert_tokens_to_ids(token))
    shape = dict(patch_size=16, temporal_patch_size=2, merge_size=2, image_mean=[0.5] * 3, image_std=[0.5] * 3)
    images = Qwen2VLImageProcessor(size=dict(shortest_edge=65536, longest_edge=16777216), **shape)
    template = template or (
        "{% for m in messages %}<|im_start|>{{ m.role }}\n{% for c in m.content %}{{ c.text }}{% endfor %}"
        "<|im_end|>\n{% endfor %}"
    )
    return Qwen3VLProcessor(
        image_processor=images, tokenizer=tok, video_processor=Qwen3VLVideoProcessor(**shape), chat_template=template
    )


def vl_config(tok, text, vision):
    from transformers import Qwen3VLConfig

    ids = {k: tok.convert_tokens_to_ids(v) for k, v in [
        ("image_token_id", IMAGE), ("video_token_id", "<|video_pad|>"),
        ("vision_start_token_id", "<|vision_start|>"), ("vision_end_token_id", "<|vision_end|>")]}
    text = {**text, "rope_scaling": MROPE if text is TEXT else {**MROPE, "mrope_section": [24, 20, 20]}}
    c = Qwen3VLConfig(text_config=text, vision_config=vision, **ids)
    c._attn_implementation = "eager"
    return c


def picture(w, h, k):
    """A picture any language can repeat."""
    y, x, c = np.mgrid[0:h, 0:w, 0:3]
    return torch.from_numpy(((x * (3 + c) + y * (5 - c) + 40 * k) % 256).astype(np.uint8))


def see(img):
    """The picture `[h, w, 3]` as the text encoder gets it: in 0 to 1, before its processor."""
    x = img.permute(2, 0, 1).float() / 255
    h, w = x.shape[1:]
    scale = min(1.0, math.sqrt(384 * 384 / (h * w)))
    nh, nw = max(round(h * scale), 28), max(round(w * scale), 28)
    if (nh, nw) != (h, w):
        x = F.interpolate(x[None], size=(nh, nw), mode="bicubic", antialias=True)[0].clamp(0, 1)
    return x


def shrink(img):
    """The picture `[h, w, 3]` as the autoencoder gets it, `[3, h, w]` in -1 to 1."""
    x = img.permute(2, 0, 1).float()[None] / 255
    h, w = x.shape[2:]
    nh, nw = float(h), float(w)
    if h * w > 1024 * 1024:
        nh, nw = math.sqrt(1024 * 1024 * h / w), math.sqrt(1024 * 1024 / (h / w))
    nh, nw = (max(16, int(round(n / 16)) * 16) for n in (nh, nw))
    if (nh, nw) != (h, w):
        x = F.interpolate(x, size=(nh, nw), mode="bilinear")
    return x[0] * 2 - 1


def pack(z):
    """`[1, c, h, w]` latent pixels to tokens."""
    b, c, h, w = z.shape
    return z.view(b, c, h // 2, 2, w // 2, 2).permute(0, 2, 4, 1, 3, 5).reshape(b, h * w // 4, 4 * c)


def unpack(x, h, w):
    """Tokens of a picture of `[h, w]` tokens to `[1, c, 1, 2 h, 2 w]` latent pixels."""
    c = x.shape[2] // 4
    return x.view(1, h, w, c, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape(1, c, 1, 2 * h, 2 * w)


def moments(vae):
    return (torch.tensor(v).view(1, -1, 1, 1, 1) for v in (vae.config.latents_mean, vae.config.latents_std))


def encode_reference(vae, img):
    """The tokens of a reference and its `[h, w]`."""
    mean, std = moments(vae)
    z = (vae.encode(shrink(img)[None, :, None]).latent_dist.mode() - mean) / std
    return pack(z[:, :, 0])[0], [z.shape[3] // 2, z.shape[4] // 2]


def decode(vae, x, h, w):
    mean, std = moments(vae)
    y = vae.decode(unpack(x, h, w) * std + mean).sample[0, :, 0]
    return ((y / 2 + 0.5).clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0), y


def prompt_batch(proc, prompt, seen):
    """Ids and inputs of a prompt about pictures. The end of the template is tokenized apart."""
    images = "".join(f"Picture {i + 1}: <|vision_start|>{IMAGE}<|vision_end|>" for i in range(len(seen)))
    batch = proc(text=[PREFIX + images + prompt], images=seen or None, return_tensors="pt", do_rescale=False)
    end = proc.tokenizer(SUFFIX, return_tensors="pt").input_ids
    batch["input_ids"] = torch.cat([batch.input_ids, end], 1)
    batch["attention_mask"] = torch.ones_like(batch.input_ids)
    batch["mm_token_type_ids"] = (batch.input_ids == proc.tokenizer.image_token_id).int()
    return batch


def forward(model, x, states, t, size, refs=None, ref_sizes=()):
    """The velocity of `x`, `[1, h w, c]`. References follow it, on frames of their own and at the time 0."""
    n, text = x.shape[1], states.shape[1]
    ids = [torch.zeros(text, 3)]
    for frame, (h, w) in enumerate([size, *ref_sizes]):
        y, z = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        ids.append(torch.stack([torch.full_like(y, frame), y, z], -1).reshape(-1, 3).float())
    rope = model.rotary_emb(torch.cat(ids))
    temb = model.time_embed(torch.tensor([t]), dtype=torch.float32)
    mod = model.time_mod_proj(F.gelu(temb, approximate="tanh"))
    if refs is not None:
        still = model.time_embed(torch.tensor([0.0]), dtype=torch.float32)
        still = model.time_mod_proj(F.gelu(still, approximate="tanh"))
        # One time for each token.
        mod = torch.cat([mod.expand(1, text + n, -1), still.expand(1, refs.shape[1], -1)], 1)
        x = torch.cat([x, refs], 1)
    h = torch.cat([model.txt_in(model.text_fusion(states)), model.img_in(x)], 1)
    for block in model.transformer_blocks:
        h = block(h, mod, rope, None)
    return model.final_layer(h[:, text : text + n], temb)


def sigmas_of(steps, tokens, turbo):
    """The noise levels of the pipeline."""
    from diffusers import FlowMatchEulerDiscreteScheduler
    from diffusers.pipelines.krea2.pipeline_krea2 import calculate_shift

    s = FlowMatchEulerDiscreteScheduler(**SCHEDULER)
    mu = 1.15 if turbo else calculate_shift(tokens, 256, 6400, 0.5, 1.15)
    s.set_timesteps(sigmas=np.linspace(1.0, 1 / steps, steps), mu=mu)
    return s.sigmas


def denoise(model, x, states, sigmas, size, negative=None, guidance=0.0, refs=None, ref_sizes=(), note=None):
    for i, (s, to) in enumerate(zip(sigmas[:-1], sigmas[1:])):
        t = float(s * 1000 / 1000)
        v = forward(model, x, states, t, size, refs, ref_sizes)
        if negative is not None:
            v = v + guidance * (v - forward(model, x, negative, t, size, refs, ref_sizes))
        x = x + (to - s) * v
        if note:
            note(i, v)
    return x


LORA = {
    "blocks.0.attn.wq": (64, 64), "blocks.1.attn.wk": (32, 64), "blocks.2.attn.gate": (64, 64),
    "blocks.0.attn.wo": (64, 64), "blocks.1.mlp.down": (64, 96), "blocks.2.mlp.up": (96, 64),
    "txtfusion.projector": (1, 3), "txtfusion.layerwise_blocks.1.attn.wv": (32, 64),
    "txtfusion.refiner_blocks.0.mlp.gate": (96, 64), "first": (64, 16), "last.linear": (16, 64),
    "tmlp.0": (64, 32), "tproj.1": (384, 64), "txtmlp.3": (64, 64),
}


def tiny_lora():
    """A LoRA with the names of ComfyUI's, some of whose layers have an alpha or change a bias."""
    out = {}
    for i, (module, (rows, cols)) in enumerate(LORA.items()):
        rank = 1 if module == "txtfusion.projector" else 4
        out[f"diffusion_model.{module}.lora_down.weight"] = [rank, cols]
        out[f"diffusion_model.{module}.lora_up.weight"] = [rows, rank]
        if i % 2 == 0:
            out[f"diffusion_model.{module}.alpha"] = []
        if not module.startswith(("blocks", "txtfusion")):
            out[f"diffusion_model.{module}.diff_b"] = [rows]
    return out


def merge(state, prefix, lora, strength, blocks=True):
    """Add a LoRA to the tensors of the module `prefix`, which have the names of diffusers."""
    modules = {}
    for key, v in lora.items():
        m = re.fullmatch(r"(?:diffusion_model\.|transformer\.)?(.+?)\.(lora_(?:down|up|A|B)\.weight|alpha|diff_b)", key)
        what = m[2].replace("lora_down", "lora_A").replace("lora_up", "lora_B")
        modules.setdefault(diffusers_name(m[1] + ".weight").removesuffix(".weight"), {})[what] = v.float()
    for module, t in modules.items():
        if not f"{module}.".startswith(prefix):
            continue
        if not blocks and module.startswith("transformer_blocks."):
            continue
        name = module[len(prefix) :]
        if "lora_A.weight" in t:
            rank = t["lora_A.weight"].shape[0]
            factor = strength * float(t.get("alpha", torch.tensor(rank))) / rank
            state[f"{name}.weight"] = state[f"{name}.weight"] + factor * (t["lora_B.weight"] @ t["lora_A.weight"])
        if "diff_b" in t:
            state[f"{name}.bias"] = state[f"{name}.bias"] + strength * t["diff_b"]
    return state


@torch.no_grad()
def tiny(args):
    from diffusers import AutoencoderKLQwenImage, FlowMatchEulerDiscreteScheduler
    from diffusers import Krea2Pipeline, Krea2Transformer2DModel
    from transformers import Qwen3VLModel

    tok_file = f"{args.out}/tokenizer.tmp"
    tiny_tokenizer(tok_file)
    proc = processor(tok_file)
    with open(tok_file) as f:
        words = f.read()

    encoder = Qwen3VLModel(vl_config(proc.tokenizer, TEXT, VISION))
    encoder_shapes = fill(encoder)
    dit = Krea2Transformer2DModel(**DIT)
    dit_shapes = fill(dit)
    vae = AutoencoderKLQwenImage(**VAE)
    vae_shapes = fill(vae)
    parts = dict(vae=vae, text_encoder=encoder, tokenizer=proc.tokenizer, transformer=dit)
    parts |= dict(scheduler=FlowMatchEulerDiscreteScheduler(**SCHEDULER), text_encoder_select_layers=(1, 2, 3))
    raw = Krea2Pipeline(is_distilled=False, **parts)
    turbo = Krea2Pipeline(is_distilled=True, **parts)
    start = len(proc.tokenizer(PREFIX).input_ids)
    for p in (raw, turbo):
        p.set_progress_bar_config(disable=True)
        assert (p.prompt_template_encode_prefix, p.prompt_template_encode_suffix) == (PREFIX, SUFFIX)
        p.prompt_template_encode_start_idx = start
        p.prompt_template_encode_num_suffix_tokens = len(proc.tokenizer(SUFFIX).input_ids)

    # What the transformer gets of a prompt.
    pictures = [picture(120, 80, 0), picture(50, 70, 1)]
    out = {}

    def states(prompt, images=()):
        if not images:
            s, mask = raw.get_text_hidden_states(prompt)
            return s[0][mask[0]]
        got = encoder(**prompt_batch(proc, prompt, [see(p) for p in images]), output_hidden_states=True)
        return torch.stack([got.hidden_states[i] for i in (1, 2, 3)], 2)[0, start:]

    for name, prompt, images in [("text", "a red fox", []), ("empty", "", []),
                                 ("one", "a red fox", pictures[:1]), ("two", "a fox in snow", pictures)]:
        out[f"states.{name}"] = states(prompt, images)
    # A few pixels of what the networks see of pictures of many sizes.
    sizes = [(120, 80), (50, 70), (500, 400), (1200, 1000), (33, 500)]
    for i, (w, h) in enumerate(sizes):
        p = picture(w, h, i)
        grid = proc.image_processor([see(p)], do_rescale=False, return_tensors="pt")
        t, gh, gw = grid.image_grid_thw[0].tolist()
        x = grid.pixel_values.view(gh // 2, gw // 2, 2, 2, 3, 2, 16, 16)[:, :, :, :, :, 0]
        x = x.permute(4, 0, 2, 5, 1, 3, 6).reshape(3, 16 * gh, 16 * gw)
        for name, y in [("seen", x), ("latent", shrink(p))]:
            out[f"{name}.{w}x{h}"] = y.flatten()[::997]
            out[f"{name}.{w}x{h}.size"] = torch.tensor(y.shape[1:], dtype=torch.int32)
    config = json.loads(encoder.config.to_json_string())
    config["text_config"]["rope_theta"] = TEXT["rope_theta"]
    save(f"{args.out}/text.safetensors", out, config=config, shapes=encoder_shapes, tokenizer=words)

    # Autoencoder.
    g = torch.Generator().manual_seed(1)
    z = torch.randn(1, 4, 1, 4, 6, generator=g)
    rgb = torch.rand(1, 3, 1, 32, 48, generator=g) * 2 - 1
    mean, std = moments(vae)
    save(
        f"{args.out}/vae.safetensors",
        {"tokens": pack(((z - mean) / std)[:, :, 0])[0], "decoded": vae.decode(z).sample[0, :, 0],
         "rgb": rgb[0, :, 0], "encoded": pack(((vae.encode(rgb).latent_dist.mean - mean) / std)[:, :, 0])[0]},
        config=dict(vae.config),
        shapes=vae_shapes,
    )

    # Pipelines.
    out = {}

    def note(name, img, latents):
        inside = float(((img > 0) & (img < 255)).float().mean())
        print(f"{name}: {inside:.2f} of the values are neither 0 nor 255, spread {img.float().std():.1f}")
        out[name] = img
        out[f"latents.{name}"] = latents

    def run(name, p, **kw):
        kw |= dict(height=32, width=48)
        got = [p(output_type=t, generator=torch.Generator().manual_seed(42), **kw).images[0] for t in ("np", "latent")]
        note(name, torch.from_numpy((got[0] * 255).round().astype("uint8")), got[1])

    run("turbo", turbo, prompt="a red fox", num_inference_steps=8, guidance_scale=0.0)
    run("raw", raw, prompt="a red fox", num_inference_steps=4)
    run("negative", raw, prompt="a red fox", negative_prompt="blur in the snow", guidance_scale=2.0, num_inference_steps=3)
    for i, prompt in enumerate(["a red fox in the snow", "fox"]):
        run(f"batch.{i}", raw, prompt=prompt, num_inference_steps=2, guidance_scale=0.0)

    def edit(name, prompt, images, steps, is_turbo, guidance=0.0):
        noise = torch.randn(1, 4, 4, 6, generator=torch.Generator().manual_seed(42))
        refs, grids = zip(*(encode_reference(vae, p) for p in images))
        x = denoise(dit, pack(noise), states(prompt, images)[None], sigmas_of(steps, 6, is_turbo), (2, 3),
                    states("", images)[None] if guidance else None, guidance, torch.cat(refs)[None], grids)
        note(name, decode(vae, x, 2, 3)[0], x[0])

    edit("reference", "a red fox", pictures[:1], 8, True)
    edit("references", "a fox in snow", pictures, 2, False, 4.5)
    # The same function without references is the pipeline.
    x = denoise(dit, pack(torch.randn(1, 4, 4, 6, generator=torch.Generator().manual_seed(42))),
                states("a red fox")[None], sigmas_of(8, 6, True), (2, 3))
    assert (decode(vae, x, 2, 3)[0].int() - out["turbo"].int()).abs().max() <= 1

    lora_shapes = tiny_lora()
    lora = {k: synth(k, tuple(s)) for k, s in lora_shapes.items()}
    dit.load_state_dict(merge(dit.state_dict(), "", lora, 0.75))
    run("lora", turbo, prompt="a red fox", num_inference_steps=2, guidance_scale=0.0)
    schedules = {}
    for kind, steps, tokens in [("raw", 28, 4096), ("raw", 4, 24), ("raw", 1, 256), ("turbo", 8, 4096), ("turbo", 3, 9)]:
        schedules[f"{kind}.{steps}.{tokens}"] = sigmas_of(steps, tokens, kind == "turbo").tolist()
    save(f"{args.out}/pipeline.safetensors", out, config=dict(dit.config), shapes=dit_shapes, lora=lora_shapes,
         schedules=schedules, scheduler=SCHEDULER)


class Gguf:
    """Tensors of a GGUF in f32, read when asked for."""

    def __init__(self, path):
        import gguf

        self.gguf = gguf
        self.pool = ThreadPoolExecutor(4)
        self.t = {t.name: t for t in gguf.GGUFReader(path).tensors}

    def __call__(self, name, rows=None):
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
            u = raw.view(np.uint16).astype(np.uint32) << 16
            v = u.view(np.float32)
        elif t.tensor_type == kind.F16:
            v = np.asarray(raw).astype(np.float32)
        else:
            # What gguf.quants.dequantize calls, on larger pieces and in threads.
            codec = self.gguf.quants._type_traits[t.tensor_type]
            codec.init_grid()
            blocks = raw.reshape(-1, codec.type_size)
            pieces = [blocks[i : i + 16384] for i in range(0, len(blocks), 16384)]
            v = np.concatenate(list(self.pool.map(codec.dequantize_blocks, pieces))).astype(np.float32)
        return torch.from_numpy(np.ascontiguousarray(v).reshape(shape).copy())


PROMPTS = [
    "",
    "A red fox in the snow",
    "一只猫坐在窗台上，阳光明媚。",
    "  two  spaces\n\nand\ttabs, 12345 digits  ",
    "İstanbul e" + chr(0x301) + " " + chr(0x1F98A) + " ﬁ <|im_end|> <think>",
    "word " * 600,
]


def ids(args):
    """As the pipeline: cut to 512 tokens with the end of the template, which is tokenized apart."""
    from transformers import PreTrainedTokenizerFast

    tok = PreTrainedTokenizerFast(tokenizer_file=args.tokenizer)
    end = tok(SUFFIX).input_ids
    assert (len(tok(PREFIX).input_ids), len(end)) == (34, 5)
    out = {}
    for i, p in enumerate(PROMPTS):
        row = tok(PREFIX + p, truncation=True, max_length=512 + 34 - 5).input_ids + end
        out[f"ids.{i}"] = torch.tensor(row, dtype=torch.int32)
    save(args.out, out, prompts=PROMPTS)


@torch.no_grad()
def text(args):
    """The states of the text encoder, with pictures if there are any."""
    from diffusers import AutoencoderKLQwenImage
    from PIL import Image
    from transformers.models.qwen3_vl import modeling_qwen3_vl as m

    proc = processor(args.tokenizer)
    src = Gguf(args.encoder)
    big = dict(
        TEXT, vocab_size=151936, hidden_size=2560, intermediate_size=9728, num_hidden_layers=36,
        num_attention_heads=32, num_key_value_heads=8, head_dim=128,
    )
    tower = dict(
        VISION, deepstack_visual_indexes=[5, 11, 17], depth=24, hidden_size=1024, intermediate_size=4096,
        num_heads=16, num_position_embeddings=2304, out_hidden_size=2560,
    )
    cfg = vl_config(proc.tokenizer, big, tower)
    out, seen = {}, []
    if args.image:
        vae = AutoencoderKLQwenImage.from_pretrained(args.vae).float()
        tokens = []
        for i, path in enumerate(args.image):
            img = torch.from_numpy(np.array(Image.open(path).convert("RGB")))
            known, size = encode_reference(vae, img)
            tokens.append(known)
            out[f"size.{i}"] = torch.tensor(size, dtype=torch.int32)
            seen.append(see(img))
        out["known"] = torch.cat(tokens)
        del vae
    batch = prompt_batch(proc, args.prompt, seen)
    row = batch.input_ids[0]
    x = src("token_embd.weight", row.tolist())[None]
    deep, pos = [], torch.arange(len(row)).expand(3, 1, -1)
    if seen:
        tower = m.Qwen3VLVisionModel(cfg.vision_config).eval()
        tower.load_state_dict(vision_state(Gguf(args.mmproj), tower.state_dict()))
        got = tower(batch.pixel_values, grid_thw=batch.image_grid_thw)
        at = row == cfg.image_token_id
        x[0, at] = got.pooler_output
        deep = got.deepstack_features
        shell = m.Qwen3VLModel.__new__(m.Qwen3VLModel)
        torch.nn.Module.__init__(shell)
        shell.config = cfg
        pos, _ = m.Qwen3VLModel.get_rope_index(shell, row[None], at[None].int(), batch.image_grid_thw)
        out["embeds"] = got.pooler_output
        del tower
    rope = m.Qwen3VLTextRotaryEmbedding(cfg.text_config)(x, pos)
    names = {
        "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
        "self_attn.o_proj": "attn_output", "self_attn.q_norm": "attn_q_norm", "self_attn.k_norm": "attn_k_norm",
        "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down",
        "input_layernorm": "attn_norm", "post_attention_layernorm": "ffn_norm",
    }
    mask = torch.full((len(row), len(row)), float("-inf")).triu(1)[None, None]
    layer = m.Qwen3VLTextDecoderLayer(cfg.text_config, 0)
    t0 = time.time()
    states = []
    for i in range(TAPS[-1]):
        layer.load_state_dict({f"{k}.weight": src(f"blk.{i}.{v}.weight") for k, v in names.items()})
        x = layer(x, attention_mask=mask, position_embeddings=rope)
        x = x[0] if isinstance(x, tuple) else x
        # transformers records the output of the layer, before the features of the pictures are added.
        if i + 1 in TAPS:
            states.append(x[0, 34:].clone())
        if i < len(deep):
            x[0, at] += deep[i]
    print(f"text encoder {time.time() - t0:.1f} s")
    out |= {"ids": row.int(), "states": torch.stack(states, 1)}
    save(args.out, out, prompt=args.prompt)


def vision_state(src, want):
    """The tensors of a GGUF ("mmproj") under the names of transformers."""
    out = {}
    layers = sorted({int(k.split(".")[2]) for k in src.t if k.startswith("v.deepstack.")})
    for k in want:
        n = k
        for a, b in [("blocks.", "v.blk."), (".attn.qkv.", ".attn_qkv."), (".attn.proj.", ".attn_out."),
                     (".mlp.linear_fc1.", ".ffn_up."), (".mlp.linear_fc2.", ".ffn_down."), (".norm1.", ".ln1."),
                     (".norm2.", ".ln2."), ("pos_embed.", "v.position_embd.")]:
            n = n.replace(a, b)
        if n.startswith("deepstack_merger_list."):
            _, i, rest = n.split(".", 2)
            n = f"v.deepstack.{layers[int(i)]}.{rest.replace('linear_', '')}"
        n = n.replace("merger.norm.", "v.post_ln.").replace("merger.linear_fc1.", "mm.0.")
        n = n.replace("merger.linear_fc2.", "mm.2.")
        if n == "patch_embed.proj.weight":
            v = torch.stack([src("v.patch_embd.weight"), src("v.patch_embd.weight.1")], 2)
        else:
            v = src(n.replace("patch_embed.proj.bias", "v.patch_embd.bias"))
        out[k] = v.float().reshape(want[k].shape)
    return out


def original_name(name):
    """The name in the original code, which GGUF files use, of a tensor of diffusers."""
    for a, b in [("transformer_blocks.", "blocks."), ("text_fusion.", "txtfusion."), ("img_in.", "first."),
                 ("time_embed.linear_1.", "tmlp.0."), ("time_embed.linear_2.", "tmlp.2."),
                 ("time_mod_proj.", "tproj.1."), ("txt_in.norm.weight", "txtmlp.0.scale"),
                 ("txt_in.linear_1.", "txtmlp.1."), ("txt_in.linear_2.", "txtmlp.3."),
                 ("final_layer.norm.weight", "last.norm.scale"), ("final_layer.linear.", "last.linear."),
                 ("final_layer.scale_shift_table", "last.modulation.lin"), ("scale_shift_table", "mod.lin"),
                 ("attn.norm_q.weight", "attn.qknorm.qnorm.scale"), ("attn.norm_k.weight", "attn.qknorm.knorm.scale"),
                 ("norm1.weight", "prenorm.scale"), ("norm2.weight", "postnorm.scale"), ("attn.to_q.", "attn.wq."),
                 ("attn.to_k.", "attn.wk."), ("attn.to_v.", "attn.wv."), ("attn.to_out.0.", "attn.wo."),
                 ("attn.to_gate.", "attn.gate."), (".ff.", ".mlp.")]:
        name = name.replace(a, b)
    return name


def diffusers_name(name):
    """The other way round, for the layers a LoRA may change."""
    if name.startswith(("transformer_blocks.", "text_fusion.", "img_in.", "time_", "txt_in.", "final_layer.")):
        return name
    starts = {"blocks.": "transformer_blocks.", "txtfusion.": "text_fusion.", "first.": "img_in.",
              "tmlp.0.": "time_embed.linear_1.", "tmlp.2.": "time_embed.linear_2.", "tproj.1.": "time_mod_proj.",
              "txtmlp.1.": "txt_in.linear_1.", "txtmlp.3.": "txt_in.linear_2.", "last.linear.": "final_layer.linear."}
    a, b = next((a, b) for a, b in starts.items() if name.startswith(a))
    name = b + name[len(a) :]
    for a, b in [("attn.wq.", "attn.to_q."), ("attn.wk.", "attn.to_k."), ("attn.wv.", "attn.to_v."),
                 ("attn.wo.", "attn.to_out.0."), ("attn.gate.", "attn.to_gate."), (".mlp.", ".ff.")]:
        name = name.replace(a, b)
    return name


class LazyBlock(torch.nn.Module):
    """A transformer block whose weights are dequantized for the call."""

    def __init__(self, load, prefix, shell):
        super().__init__()
        self.load, self.prefix, self.shell = load, prefix, [shell]

    def forward(self, *a, **k):
        shell = self.shell[0]
        shell.load_state_dict(self.load(self.prefix, shell))
        return shell(*a, **k)


def lazy_transformer(path, lora, strength):
    from diffusers import Krea2Transformer2DModel

    src = Gguf(path)
    lora = load_file(lora) if lora else {}

    def load(prefix, module):
        state = {k: src(original_name(prefix + k)).reshape(v.shape) for k, v in module.state_dict().items()}
        # The module around the blocks has none of its own here.
        return merge(state, prefix, lora, strength, blocks=prefix != "")

    shell = Krea2Transformer2DModel(num_layers=1)
    block = shell.transformer_blocks[0]
    shell.transformer_blocks = torch.nn.ModuleList()
    shell.load_state_dict(load("", shell))
    n = 1 + max(int(k.split(".")[1]) for k in src.t if k.startswith("blocks."))
    shell.transformer_blocks.extend(LazyBlock(load, f"transformer_blocks.{i}.", block) for i in range(n))
    return shell.eval().requires_grad_(False)


@torch.no_grad()
def dit(args):
    """The velocities and the final latents of a run."""
    t = load_file(args.text)
    model = lazy_transformer(args.transformer, args.lora, args.lora_strength)
    h, w = args.height // 16, args.width // 16
    noise = pack(torch.randn(1, 16, 2 * h, 2 * w, generator=torch.Generator().manual_seed(42)))
    out = {"noise": noise[0]}
    clock = [time.time()]

    def note(i, v):
        out[f"velocity.{i}"] = v[0]
        print(f"step {i + 1}: {time.time() - clock[0]:.1f} s", flush=True)
        clock[0] = time.time()

    refs = t["known"][None] if "known" in t else None
    sizes = [t[k].tolist() for k in sorted(t) if k.startswith("size.")]
    negative = load_file(args.negative)["states"][None] if args.negative else None
    sigmas = sigmas_of(args.of_steps or args.steps, h * w, args.schedule == "turbo")[: args.steps + 1]
    x = denoise(model, noise, t["states"][None], sigmas, (h, w), negative, args.guidance, refs, sizes, note)
    out["latents"] = x[0]
    meta = dict(schedule=args.schedule, strength=args.lora_strength, guidance=args.guidance)
    save(args.out, out, size=[h, w], steps=args.of_steps or args.steps, run=args.steps, **meta)


@torch.no_grad()
def vae(args):
    from diffusers import AutoencoderKLQwenImage
    from PIL import Image
    from safetensors import safe_open

    net = AutoencoderKLQwenImage.from_pretrained(args.vae).float()
    with safe_open(args.dit, "pt") as f:
        z = f.get_tensor("latents")
        h, w = json.loads(f.metadata()["size"])
    pixels, rgb = decode(net, z[None], h, w)
    Image.fromarray(pixels.numpy(), "RGB").save(args.out + ".png")
    known, size = encode_reference(net, pixels)
    assert size == [h, w]
    save(args.out, {"rgb": rgb, "pixels": pixels, "encoded": known})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for f, names in [(tiny, "out"), (ids, "out tokenizer"), (text, "out tokenizer encoder prompt"),
                     (dit, "out text transformer"), (vae, "out dit vae")]:
        s = sub.add_parser(f.__name__)
        s.set_defaults(run=f)
        for n in names.split():
            s.add_argument(n)
        if f is text:
            s.add_argument("--mmproj")
            s.add_argument("--vae")
            s.add_argument("--image", action="append")
        if f is dit:
            s.add_argument("--width", type=int, default=256)
            s.add_argument("--height", type=int, default=256)
            s.add_argument("--steps", type=int, default=8)
            s.add_argument("--of-steps", type=int, help="run only the first --steps of a schedule this long")
            s.add_argument("--schedule", default="turbo", choices=["turbo", "raw"])
            s.add_argument("--negative", help="what `text` wrote for the negative prompt")
            s.add_argument("--guidance", type=float, default=0.0)
            s.add_argument("--lora")
            s.add_argument("--lora-strength", type=float, default=1.0)
    args = p.parse_args()
    torch.manual_seed(0)
    args.run(args)


if __name__ == "__main__":
    main()
