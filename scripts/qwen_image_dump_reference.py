#!/usr/bin/env python3
"""Reference tensors for crates/rlx-qwen-image, from diffusers and transformers.

    qwen_image_dump_reference.py tiny OUT_DIR           fixtures of small random models
    qwen_image_dump_reference.py ids  OUT TOKENIZER.json  token ids of a few prompts
    qwen_image_dump_reference.py text OUT TOKENIZER.json ENCODER.gguf PROMPT
                                      [--mmproj FILE --vae DIR --image FILE... --image-size N]
    qwen_image_dump_reference.py dit  OUT TEXT TRANSFORMER.gguf [--width N] [--height N] [--steps N]
    qwen_image_dump_reference.py vae  OUT DIT VAE_DIR

The tiny models have no stored weights: every value is a hash of the tensor's name and position
(`synth`), which the Rust tests repeat. The real-weight commands dequantize one layer at a time to
f32, so that the whole model runs exactly in a few GB.

Needs torch, diffusers >= 0.43, transformers >= 5.10, tokenizers, gguf, safetensors, pillow.
"""

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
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


SYSTEM = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"
IMAGE = "<|image_pad|>"
TURBO = [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568]
SCHEDULER = dict(
    base_image_seq_len=256,
    base_shift=0.5,
    max_image_seq_len=8192,
    max_shift=0.9,
    num_train_timesteps=1000,
    shift=1.0,
    shift_terminal=0.02,
    time_shift_type="exponential",
    use_dynamic_shifting=True,
)

DIT = dict(
    patch_size=1,
    in_channels=4,
    out_channels=4,
    num_layers=3,
    attention_head_dim=16,
    num_attention_heads=3,
    context_in_dim=64,
    mlp_ratio=2,
    axes_dims_rope=[4, 6, 6],
    eps=1e-6,
    causal_condition=True,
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
    decoder_base_dim=6,
    z_dim=4,
    dim_mult=[1, 2, 4, 8, 8],
    num_res_blocks=1,
    temperal_downsample=[False, True, True, True],
    latents_mean=[0.5, -0.25, 0.125, 1.0],
    latents_std=[1.5, 2.0, 0.75, 1.25],
)
SPECIAL = ["<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", IMAGE, "<|video_pad|>"]
WORDS = "? system user assistant Comprehend and analyze the provided prompt. a red fox in snow blur 1 2 3".split()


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


def picture(w, h, seed, alpha):
    """Smooth colors with a little noise."""
    from PIL import Image

    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    waves = [np.sin(x / (9 + 5 * c) + seed) * np.cos(y / (14 - 3 * c)) for c in range(3)]
    rgb = np.stack(waves, -1) * 100 + 128 + rng.normal(0, 8, (h, w, 3))
    a = np.clip(255 * (1.3 - np.hypot(x / w - 0.5, y / h - 0.5) * 2), 0, 255) if alpha else np.full((h, w), 255)
    out = np.concatenate([rgb, a[..., None]], -1).clip(0, 255).astype(np.uint8)
    return Image.fromarray(out, "RGBA")


@torch.no_grad()
def tiny(args):
    from diffusers import AutoencoderKLQwenImage21, FlowMatchEulerDiscreteScheduler
    from diffusers import QwenImage21Pipeline, QwenImage21Transformer2DModel
    from transformers import Qwen3VLForConditionalGeneration

    tok_file = f"{args.out}/tokenizer.json"
    tiny_tokenizer(tok_file)
    proc = processor(tok_file)

    encoder = Qwen3VLForConditionalGeneration(vl_config(proc.tokenizer, TEXT, VISION))
    encoder_shapes = fill(encoder)
    dit = QwenImage21Transformer2DModel(**DIT)
    dit_shapes = fill(dit)
    vae = AutoencoderKLQwenImage21(**VAE)
    vae_shapes = fill(vae)
    base = FlowMatchEulerDiscreteScheduler(**SCHEDULER)
    plain = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=1.0)
    parts = dict(vae=vae, text_encoder=encoder, processor=proc, transformer=dit)
    pipe = QwenImage21Pipeline(scheduler=base, **parts)
    turbo = QwenImage21Pipeline(scheduler=plain, sample_sigmas=TURBO, **parts)
    for p in (pipe, turbo):
        p.set_progress_bar_config(disable=True)

    # What the transformer gets of a prompt.
    pictures = [picture(300, 200, 1, True), picture(160, 230, 2, False)]
    sizes = [(256, 288), (320, 224)]
    out = {f"picture.{i}": torch.from_numpy(np.array(p)) for i, p in enumerate(pictures)}
    seen = [pipe.image_processor.resize(p, width=w, height=h) for p, (h, w) in zip(pictures, sizes)]
    for i, p in enumerate(seen):
        out[f"seen.{i}"] = torch.from_numpy(np.array(p))
    for name, prompt, images in [("text", "a red fox", None), ("empty", "", None),
                                 ("one", "a red fox", seen[:1]), ("two", "a fox in snow", seen)]:
        states, mask, _ = pipe._get_qwen_prompt_embeds(prompt, images)
        out[f"states.{name}"] = states[0][mask[0].bool()]
    config = json.loads(encoder.config.to_json_string())
    config["text_config"]["rope_theta"] = TEXT["rope_theta"]
    save(f"{args.out}/text.safetensors", out, config=config, shapes=encoder_shapes)

    # Autoencoder.
    g = torch.Generator().manual_seed(1)
    z = torch.randn(1, 4, 1, 4, 6, generator=g)
    rgba = torch.rand(1, 4, 1, 64, 96, generator=g) * 2 - 1
    save(
        f"{args.out}/vae.safetensors",
        {"z": z[0, :, 0], "decoded": vae.decode(z).sample[0, :, 0],
         "rgba": rgba[0, :, 0], "mean": vae.encode(rgba).latent_dist.mean[0, :, 0]},
        config=dict(vae.config),
        shapes=vae_shapes,
    )

    # Pipelines.
    out = {}

    def run(name, p, **kw):
        img = p(output_type="np", generator=torch.Generator().manual_seed(42), **kw).images[0]
        out[name] = torch.from_numpy((img * 255).round().astype("uint8"))
        inside = float(((out[name] > 0) & (out[name] < 255)).float().mean())
        print(f"{name}: {inside:.2f} of the values are neither 0 nor 255")

    size = dict(height=64, width=96)
    run("turbo", turbo, prompt="a red fox", **size)
    run("base", pipe, prompt="a red fox", num_inference_steps=4, **size)
    run("cfg", pipe, prompt="a red fox", negative_prompt="blur", true_cfg_scale=3.0, num_inference_steps=3, **size)
    # Together, the pipeline would place the shorter prompt's picture as if its padding were text.
    for i, prompt in enumerate(["a red fox in the snow", "fox"]):
        run(f"batch.{i}", pipe, prompt=prompt, num_inference_steps=2, **size)
    run("edit", turbo, prompt="a red fox", image=pictures[:1], output_resolution=256)
    run("two", pipe, prompt="a fox in snow", image=pictures, output_resolution=256, num_inference_steps=2, **size)
    run("edit_cfg", pipe, prompt="a fox", negative_prompt="blur in snow", true_cfg_scale=2.0, image=pictures[1:],
        output_resolution=256, num_inference_steps=2, **size)
    schedules = {}
    for steps, tokens in [(40, 4096), (4, 24), (2, 256), (8, 10000)]:
        mu = (0.9 - 0.5) / (8192 - 256) * tokens + (0.5 - (0.9 - 0.5) / (8192 - 256) * 256)
        base.set_timesteps(sigmas=np.linspace(1.0, 1 / steps, steps), mu=mu)
        schedules[f"{steps}.{tokens}"] = base.sigmas.tolist()
    save(f"{args.out}/pipeline.safetensors", out, config=dict(dit.config), shapes=dit_shapes, schedules=schedules)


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
]


def template(prompt, images=0):
    slots = " ".join(f"<image{i + 1}><|vision_start|>{IMAGE}<|vision_end|>" for i in range(images))
    return f"{SYSTEM}<|im_start|>user\n{slots}{prompt or ' '}<|im_end|>\n<|im_start|>assistant\n"


def ids(args):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(args.tokenizer)
    out = {f"ids.{i}": torch.tensor(tok.encode(template(p)).ids, dtype=torch.int32) for i, p in enumerate(PROMPTS)}
    save(args.out, out, prompts=PROMPTS)


@torch.no_grad()
def text(args):
    """The states of the text encoder, with pictures if there are any."""
    from diffusers import AutoencoderKLQwenImage21
    from diffusers.image_processor import VaeImageProcessor
    from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import calculate_dimensions
    from PIL import Image
    from transformers.models.qwen3_vl import modeling_qwen3_vl as m

    proc = processor(args.tokenizer)
    src = Gguf(args.encoder)
    big = dict(
        TEXT, vocab_size=151936, hidden_size=4096, intermediate_size=12288, num_hidden_layers=36,
        num_attention_heads=32, num_key_value_heads=8, head_dim=128,
    )
    tower = dict(
        VISION, deepstack_visual_indexes=[8, 16, 24], depth=27, hidden_size=1152, intermediate_size=4304,
        num_heads=16, num_position_embeddings=2304, out_hidden_size=4096,
    )
    cfg = vl_config(proc.tokenizer, big, tower)
    out, seen = {}, []
    if args.image:
        resizer = VaeImageProcessor(vae_scale_factor=16)
        vae = AutoencoderKLQwenImage21.from_pretrained(args.vae).float()
        mean, std = (torch.tensor(v).view(1, -1, 1, 1, 1) for v in (vae.config.latents_mean, vae.config.latents_std))
        latents = []
        for path in args.image:
            img = Image.open(path).convert("RGBA")
            w, h, _ = calculate_dimensions(args.image_size**2, img.width / img.height)
            z = vae.encode(resizer.preprocess(img, width=w, height=h).unsqueeze(2)).latent_dist.mode()
            latents.append(((z - mean) / std)[0, :, 0].flatten(1).T)
            out[f"size.{len(seen)}"] = torch.tensor([h // 16, w // 16], dtype=torch.int32)
            small = resizer.resize(img, width=w, height=h)
            white = Image.new("RGB", small.size, (255, 255, 255))
            white.paste(small, mask=small.getchannel("A"))
            seen.append(white)
        out["known"] = torch.cat(latents)
        del vae
    batch = proc(text=[template(args.prompt, len(seen))], images=seen or None, return_tensors="pt")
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
    for i in range(36):
        layer.load_state_dict({f"{k}.weight": src(f"blk.{i}.{v}.weight") for k, v in names.items()})
        x = layer(x, attention_mask=mask, position_embeddings=rope)
        x = x[0] if isinstance(x, tuple) else x
        if i < len(deep):
            x[0, at] += deep[i]
    print(f"text encoder {time.time() - t0:.1f} s")
    drop = len(proc.tokenizer(SYSTEM).input_ids)
    out |= {"ids": row.int(), "states": x[0, drop:], "pads": (row[drop:] == cfg.image_token_id).int()}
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


class LazyBlock(torch.nn.Module):
    """A transformer block whose weights are dequantized for the call."""

    def __init__(self, src, prefix, shell):
        super().__init__()
        self.src, self.prefix, self.shell = src, prefix, [shell]

    @property
    def attn(self):
        return self.shell[0].attn

    def forward(self, *a, **k):
        shell, p = self.shell[0], self.prefix
        state = {}
        for name in shell.state_dict():
            both = f"{p}.img_mlp.gate_up.weight"
            if name.startswith(("img_mlp.gate_layer.", "img_mlp.proj.")) and both in self.src.t:
                state[name] = self.src(both).chunk(2)[name.startswith("img_mlp.proj.")]
            else:
                state[name] = self.src(f"{p}.{name}")
        shell.load_state_dict(state)
        return shell(*a, **k)


def lazy_transformer(path):
    from diffusers import QwenImage21Transformer2DModel

    src = Gguf(path)
    prefix = "model.diffusion_model."
    src.t = {k.removeprefix(prefix): v for k, v in src.t.items()}
    shell = QwenImage21Transformer2DModel(num_layers=1)
    block = shell.transformer_blocks[0]
    shell.transformer_blocks = torch.nn.ModuleList()
    shell.load_state_dict({k: src(k).reshape(v.shape) for k, v in shell.state_dict().items()})
    n = 1 + max(int(k.split(".")[1]) for k in src.t if k.startswith("transformer_blocks."))
    shell.transformer_blocks.extend(LazyBlock(src, f"transformer_blocks.{i}", block) for i in range(n))
    return shell.eval().requires_grad_(False)


@torch.no_grad()
def dit(args):
    """The first velocity prediction, and the denoising run of Turbo."""
    from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVCache

    t = load_file(args.text)
    model = lazy_transformer(args.transformer)
    h, w = args.height // 16, args.width // 16
    noise = torch.randn(1, 1, 64, h, w, generator=torch.Generator().manual_seed(42))
    x = noise.view(1, 64, h * w).transpose(1, 2)
    known = t.get("known")
    shapes = [(1, *t[k].tolist()) for k in sorted(k for k in t if k.startswith("size."))] + [(1, h, w)]
    pads = torch.cat([t["pads"].bool(), torch.ones(h * w // 4, dtype=torch.bool)])[None]
    cache = QwenImage21KVCache(len(model.transformer_blocks))
    out = {"noise": x[0]}
    sigmas = TURBO + [0.0]
    for i in range(args.steps):
        t0 = time.time()
        v = model(
            hidden_states=x if known is None else torch.cat([known[None], x], 1),
            timestep=torch.tensor([sigmas[i]]),
            encoder_hidden_states=t["states"][None],
            encoder_hidden_states_mask=None,
            img_shapes=[shapes],
            img_mask=pads,
            kv_cache=cache,
            kv_cache_mode="extract" if i == 0 else "cached",
            return_dict=False,
        )[0][:, -h * w :]
        out[f"velocity.{i}"] = v[0]
        x = x + (sigmas[i + 1] - sigmas[i]) * v
        print(f"step {i + 1}: {time.time() - t0:.1f} s", flush=True)
    out["latents"] = x[0]
    save(args.out, out, size=[h, w])


@torch.no_grad()
def vae(args):
    from diffusers import AutoencoderKLQwenImage21
    from PIL import Image
    from safetensors import safe_open

    net = AutoencoderKLQwenImage21.from_pretrained(args.vae).float()
    with safe_open(args.dit, "pt") as f:
        z = f.get_tensor("latents")
        h, w = json.loads(f.metadata()["size"])
    mean, std = (torch.tensor(v).view(1, -1, 1, 1, 1) for v in (net.config.latents_mean, net.config.latents_std))
    rgba = net.decode(z.T.reshape(1, -1, 1, h, w) * std + mean).sample[0, :, 0]
    pixels = ((rgba / 2 + 0.5).clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0)
    Image.fromarray(pixels.numpy(), "RGBA").save(args.out + ".png")
    save(args.out, {"rgba": rgba, "pixels": pixels})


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
            s.add_argument("--image-size", type=int, default=1024)
        if f is dit:
            s.add_argument("--width", type=int, default=256)
            s.add_argument("--height", type=int, default=256)
            s.add_argument("--steps", type=int, default=8)
    args = p.parse_args()
    torch.manual_seed(0)
    args.run(args)


if __name__ == "__main__":
    main()
