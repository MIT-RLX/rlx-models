#!/usr/bin/env python3
"""Reference tensors for crates/rlx-z-image, from diffusers, transformers and comfy-kitchen.

    z_image_dump_reference.py tiny  OUT_DIR            fixtures of small random models
    z_image_dump_reference.py quant OUT_DIR            fixture of the ComfyUI weight formats
    z_image_dump_reference.py ids   OUT TOKENIZER_DIR  token ids of a few prompts
    z_image_dump_reference.py text  OUT TOKENIZER_DIR ENCODER.gguf PROMPT
    z_image_dump_reference.py dit   OUT TEXT TRANSFORMER.gguf [--size N] [--steps N] [--blocks N]
    z_image_dump_reference.py vae   OUT DIT VAE_DIR
    z_image_dump_reference.py img2img OUT TEXT TRANSFORMER.gguf VAE_DIR IMAGE [--strength X]

The tiny models have no stored weights: every value is a hash of the tensor's name and position
(`synth`), which the Rust tests repeat. The real-weight commands dequantize one layer at a time to
f32, so that the whole model runs exactly in a few GB.

Needs torch, diffusers >= 0.43, transformers >= 5, gguf, safetensors, pillow; `quant` also
comfy-kitchen.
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


DIT = dict(
    all_patch_size=[2],
    all_f_patch_size=[1],
    in_channels=4,
    dim=96,
    n_layers=2,
    n_refiner_layers=2,
    n_heads=3,
    n_kv_heads=3,
    norm_eps=1e-5,
    qk_norm=True,
    cap_feat_dim=64,
    rope_theta=256.0,
    t_scale=1000.0,
    axes_dims=[8, 12, 12],
    axes_lens=[128, 64, 64],
)
TEXT = dict(
    vocab_size=300,
    hidden_size=64,
    intermediate_size=96,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=24,
    max_position_embeddings=512,
    rms_norm_eps=1e-6,
    rope_theta=1000000.0,
    hidden_act="silu",
    attention_bias=False,
    tie_word_embeddings=True,
    use_sliding_window=False,
)
VAE = dict(
    in_channels=3,
    out_channels=3,
    latent_channels=4,
    layers_per_block=1,
    norm_num_groups=4,
    block_out_channels=[8, 12, 16, 16],
    down_block_types=["DownEncoderBlock2D"] * 4,
    up_block_types=["UpDecoderBlock2D"] * 4,
    act_fn="silu",
    mid_block_add_attention=True,
    use_quant_conv=False,
    use_post_quant_conv=False,
    scaling_factor=0.3611,
    shift_factor=0.1159,
)


def tiny(args):
    from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, ZImageTransformer2DModel
    from diffusers import ZImageImg2ImgPipeline, ZImagePipeline
    from transformers import Qwen3Config, Qwen3Model

    # Text encoder. The pipeline pads to 512 and takes the states of the real tokens.
    text = Qwen3Model(Qwen3Config(**TEXT, attn_implementation="eager"))
    text_shapes = fill(text)
    ids = [[5, 9, 250, 11, 7], [int(i * 37 % 300) for i in range(40)], [3, 4, 8]]
    states = []
    for row in ids:
        pad = torch.full((1, 64), 1)
        pad[0, : len(row)] = torch.tensor(row)
        mask = (torch.arange(64) < len(row))[None]
        out = text(input_ids=pad, attention_mask=mask, output_hidden_states=True)
        states.append(out.hidden_states[-2][0][mask[0]])
    save(
        f"{args.out}/text.safetensors",
        {f"ids.{i}": torch.tensor(r, dtype=torch.int32) for i, r in enumerate(ids)}
        | {f"hidden.{i}": s for i, s in enumerate(states)},
        config={**TEXT, "model_type": "qwen3"},
        shapes=text_shapes,
    )

    # Transformer.
    dit = ZImageTransformer2DModel(**DIT)
    dit_shapes = fill(dit)
    g = torch.Generator().manual_seed(1)
    out = {}
    # (latent h, latent w, caption): padded image and caption, neither padded, a longer caption,
    # and the smallest picture.
    cap32 = torch.randn(32, 64, generator=g)
    for i, (h, w, cap) in enumerate([(8, 12, states[0]), (8, 16, cap32), (6, 6, states[1]), (2, 2, states[2])]):
        x = torch.randn(4, 1, h, w, generator=g)
        t = torch.tensor([[0.0, 0.3, 0.77, 1.0][i]])
        y = dit([x], t, [cap], return_dict=False)[0][0]
        out |= {f"x.{i}": x[:, 0], f"t.{i}": t, f"cap.{i}": cap, f"y.{i}": y[:, 0]}
    save(f"{args.out}/transformer.safetensors", out, config=dict(dit.config), shapes=dit_shapes)

    # Autoencoder.
    vae = AutoencoderKL(**VAE)
    vae_shapes = fill(vae)
    z = torch.randn(1, 4, 6, 4, generator=g)
    rgb = torch.rand(1, 3, 48, 32, generator=g) * 2 - 1
    save(
        f"{args.out}/vae.safetensors",
        {
            "z": z[0],
            "decoded": vae.decode(z / vae.config.scaling_factor + vae.config.shift_factor).sample[0],
            "rgb": rgb[0],
            "moments": torch.cat([(d := vae.encode(rgb).latent_dist).mean, d.logvar], 1)[0],
        },
        config=dict(vae.config),
        shapes=vae_shapes,
    )

    # Pipelines, latents and pixels.
    sched = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=3.0)
    pipe = ZImagePipeline(scheduler=sched, vae=vae, text_encoder=None, tokenizer=None, transformer=dit)
    pipe.set_progress_bar_config(disable=True)
    out = {}

    def run(name, p=pipe, **kw):
        lat = p(output_type="latent", **{**kw, "generator": torch.Generator().manual_seed(42)}).images
        img = p(output_type="np", **{**kw, "generator": torch.Generator().manual_seed(42)}).images
        out[f"{name}.latents"] = lat
        out[f"{name}.image"] = torch.from_numpy((img * 255).round().astype("uint8"))

    size = dict(height=64, width=96)
    run("turbo", prompt_embeds=[states[0]], guidance_scale=0.0, num_inference_steps=8, **size)
    # Captions of different length, so that diffusers pads and masks the batch.
    cfg = dict(prompt_embeds=[states[0]], negative_prompt_embeds=[states[1]], num_inference_steps=4, **size)
    run("cfg", guidance_scale=3.0, **cfg)
    run("cfg_norm", guidance_scale=3.0, cfg_normalization=0.7, cfg_truncation=0.4, **cfg)
    run("two", prompt_embeds=[states[1]], guidance_scale=0.0, num_inference_steps=2, num_images_per_prompt=2, **size)

    from PIL import Image

    yy, xx = np.mgrid[0:70, 0:101]
    picture = np.stack([(xx * 5 + yy) % 256, (yy * 7) % 256, (xx * yy) % 256], -1).astype("uint8")
    i2i = ZImageImg2ImgPipeline(scheduler=sched, vae=vae, text_encoder=None, tokenizer=None, transformer=dit)
    i2i.set_progress_bar_config(disable=True)
    run("img2img", i2i, image=Image.fromarray(picture), strength=0.6, prompt_embeds=[states[0]],
        guidance_scale=0.0, num_inference_steps=8)
    out["picture"] = torch.from_numpy(picture)
    for steps in (1, 2, 8, 9):
        for shift in (3.0, 6.0):
            s = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=shift)
            s.set_timesteps(steps, sigmas=torch.linspace(1.0, 1 / steps, steps).tolist())
            out[f"sigmas.{steps}.{int(shift)}"] = s.sigmas
    s = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True)
    s.set_timesteps(8, sigmas=torch.linspace(1.0, 1 / 8, 8).tolist(), mu=0.8)
    out["sigmas.dynamic"] = s.sigmas
    out["randn.48"] = torch.randn(48, generator=torch.Generator().manual_seed(7))
    out["randn.37"] = torch.randn(37, generator=torch.Generator().manual_seed((5 << 32) + 7))
    save(f"{args.out}/pipeline.safetensors", out)


def quant(args):
    """One linear layer in each ComfyUI format and what comfy-kitchen makes of it."""
    import comfy_kitchen as ck
    from comfy_kitchen.tensor.int8_utils import _build_hadamard, _rotate_weight

    rows, cols = 160, 256
    w = synth("layer.weight", (rows, cols))
    x = torch.randn(3, cols, generator=torch.Generator().manual_seed(3))
    out, conf = {"x": x}, {}

    def layer(name, fmt, dequantized, **tensors):
        for k, v in tensors.items():
            out[f"{name}.{k}"] = v
        out[f"y.{name}"] = x @ dequantized.float().T
        conf[name] = fmt

    s = w.abs().max() / 448
    q = (w / s).to(torch.float8_e4m3fn)
    layer("fp8", {"format": "float8_e4m3fn"}, q.float() * s, weight=q, weight_scale=s.reshape(()))
    q = w.to(torch.float8_e4m3fn)
    layer("plain_fp8", None, q.float(), weight=q)

    s = w.abs().max() / (448 * 6)
    q, b = ck.quantize_nvfp4(w, s, pad_16x=False)
    d = ck.dequantize_nvfp4(q, s, b, output_type=torch.float32)
    if b.dtype == torch.uint8:
        b = b.view(torch.float8_e4m3fn)
    layer("nvfp4", {"format": "nvfp4"}, d, weight=q, weight_scale=b.reshape(-1, cols // 16), weight_scale_2=s.reshape(()))

    for name, v, rot in [("int8", w, False), ("convrot", _rotate_weight(w, _build_hadamard(256), 256), True)]:
        s = v.abs().amax(1, keepdim=True) / 127
        q = (v / s).round().clamp(-127, 127).to(torch.int8)
        d = q.float() * s
        if rot:
            d = _rotate_weight(d, _build_hadamard(256), 256)
        fmt = {"format": "int8_tensorwise"} | ({"convrot": True, "convrot_groupsize": 256} if rot else {})
        layer(name, fmt, d, weight=q, weight_scale=s)
    print({k: ((out[f"y.{k}"] - x @ w.T).norm() / (x @ w.T).norm()).item() for k in conf})
    save(f"{args.out}/quant.safetensors", out, layers=conf)


# Real weights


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
        else:
            # What gguf.quants.dequantize calls, on larger pieces and in threads.
            codec = self.gguf.quants._type_traits[t.tensor_type]
            codec.init_grid()
            blocks = raw.reshape(-1, codec.type_size)
            pieces = [blocks[i : i + 16384] for i in range(0, len(blocks), 16384)]
            v = np.concatenate(list(self.pool.map(codec.dequantize_blocks, pieces))).astype(np.float32)
        return torch.from_numpy(np.ascontiguousarray(v).reshape(shape).copy())


def template(prompt):
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"


def tokenize(directory, prompt):
    """As ZImagePipeline._encode_prompt, without the padding."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(directory)
    text = tok.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    assert text == template(prompt)
    return tok([text], max_length=512, truncation=True).input_ids[0]


PROMPTS = [
    "",
    "A red fox in the snow",
    "一只猫坐在窗台上，阳光明媚。",
    "  two  spaces\n\nand\ttabs, 12345 digits  ",
    "İstanbul e" + chr(0x301) + " " + chr(0x1F98A) + " ﬁ <|im_end|> <think>",
    "word " * 700,
]


def ids(args):
    out = {}
    for i, p in enumerate(PROMPTS):
        out[f"ids.{i}"] = torch.tensor(tokenize(args.tokenizer, p), dtype=torch.int32)
    save(args.out, out, prompts=PROMPTS)


@torch.no_grad()
def text(args):
    from transformers import Qwen3Config
    from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RotaryEmbedding

    row = tokenize(args.tokenizer, args.prompt)
    src = Gguf(args.encoder)
    n_layers = 1 + max(int(k.split(".")[1]) for k in src.t if k.startswith("blk."))
    ff, hidden = src.t["blk.0.ffn_gate.weight"].shape[::-1]
    cfg = Qwen3Config(
        vocab_size=int(src.t["token_embd.weight"].shape[1]), hidden_size=int(hidden), intermediate_size=int(ff),
        num_hidden_layers=n_layers, num_attention_heads=32, num_key_value_heads=8, head_dim=128,
        rms_norm_eps=1e-6, rope_theta=1000000.0, attn_implementation="eager",
    )
    names = {
        "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
        "self_attn.o_proj": "attn_output", "self_attn.q_norm": "attn_q_norm", "self_attn.k_norm": "attn_k_norm",
        "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down",
        "input_layernorm": "attn_norm", "post_attention_layernorm": "ffn_norm",
    }
    x = src("token_embd.weight", row)[None]
    pos = torch.arange(len(row))[None]
    rope = Qwen3RotaryEmbedding(cfg)(x, pos)
    mask = torch.full((len(row), len(row)), float("-inf")).triu(1)[None, None]
    layer = Qwen3DecoderLayer(cfg, 0)
    t0 = time.time()
    for i in range(n_layers - 1):  # hidden_states[-2]
        layer.load_state_dict({f"{k}.weight": src(f"blk.{i}.{v}.weight") for k, v in names.items()})
        x = layer(x, attention_mask=mask, position_embeddings=rope)
        x = x[0] if isinstance(x, tuple) else x
    print(f"text encoder {time.time() - t0:.1f} s")
    save(args.out, {"ids": torch.tensor(row, dtype=torch.int32), "hidden": x[0]}, prompt=args.prompt)


class LazyBlock(torch.nn.Module):
    """A transformer block whose weights are dequantized for the call."""

    def __init__(self, src, prefix, shell):
        super().__init__()
        self.src, self.prefix, self.shell = src, prefix, [shell]

    def forward(self, *a, **k):
        shell, p = self.shell[0], self.prefix
        q, key, v = self.src(f"{p}.attention.qkv.weight").chunk(3)
        state = {"attention.to_q.weight": q, "attention.to_k.weight": key, "attention.to_v.weight": v}
        for ours, theirs in [("attention.to_out.0", "attention.out"), ("attention.norm_q", "attention.q_norm"),
                             ("attention.norm_k", "attention.k_norm")]:
            state[f"{ours}.weight"] = self.src(f"{p}.{theirs}.weight")
        for n in ("attention_norm1", "attention_norm2", "ffn_norm1", "ffn_norm2", "feed_forward.w1",
                  "feed_forward.w2", "feed_forward.w3"):
            state[f"{n}.weight"] = self.src(f"{p}.{n}.weight")
        if shell.modulation:
            for s in ("weight", "bias"):
                state[f"adaLN_modulation.0.{s}"] = self.src(f"{p}.adaLN_modulation.0.{s}")
        shell.load_state_dict(state)
        return shell(*a, **k)


def lazy_transformer(path, blocks=None):
    from diffusers import ZImageTransformer2DModel
    from diffusers.models.transformers.transformer_z_image import ZImageTransformerBlock

    src = Gguf(path)
    model = ZImageTransformer2DModel(n_layers=0, n_refiner_layers=0, axes_lens=[1536, 512, 512])
    names = {"all_final_layer.2-1.": "final_layer.", "all_x_embedder.2-1.": "x_embedder."}
    state = {}
    for k, v in model.state_dict().items():
        for a, b in names.items():
            k2 = k.replace(a, b)
            if k2 != k:
                break
        state[k] = src(k2).reshape(v.shape)
    model.load_state_dict(state)
    args = (0, 3840, 30, 30, 1e-5, True)
    mod, plain = ZImageTransformerBlock(*args, modulation=True), ZImageTransformerBlock(*args, modulation=False)
    n = 1 + max(int(k.split(".")[1]) for k in src.t if k.startswith("layers."))
    n = min(n, blocks or n)
    model.noise_refiner.extend(LazyBlock(src, f"noise_refiner.{i}", mod) for i in range(2))
    model.context_refiner.extend(LazyBlock(src, f"context_refiner.{i}", plain) for i in range(2))
    model.layers.extend(LazyBlock(src, f"layers.{i}", mod) for i in range(n))
    return model.eval().requires_grad_(False)


def pipeline(cls, transformer, vae=None):
    from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler

    sched = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=3.0)
    vae = AutoencoderKL.from_pretrained(vae) if vae else AutoencoderKL(**{**VAE, "latent_channels": 16})
    return cls(scheduler=sched, vae=vae.float(), text_encoder=None, tokenizer=None, transformer=transformer)


@torch.no_grad()
def dit(args):
    """One velocity prediction at t = 0, and with --steps the whole denoising run."""
    from diffusers import ZImagePipeline

    cap = load_file(args.text)["hidden"]
    model = lazy_transformer(args.transformer, args.blocks)
    n = args.size // 8
    noise = torch.randn(1, 16, n, n, generator=torch.Generator().manual_seed(42))
    t0 = time.time()
    y = model([noise[0][:, None]], torch.tensor([0.0]), [cap], return_dict=False)[0][0][:, 0]
    print(f"one step {time.time() - t0:.1f} s", flush=True)
    out = {"noise": noise[0], "cap": cap, "velocity": y}
    save(args.out, out, blocks=args.blocks or 0, steps=0)
    if args.steps:
        pipe = pipeline(ZImagePipeline, model)
        out["latents"] = pipe(
            prompt_embeds=[cap], guidance_scale=0.0, num_inference_steps=args.steps, height=args.size,
            width=args.size, latents=noise, output_type="latent",
        ).images[0]
        print(f"{args.steps} steps {time.time() - t0:.1f} s in all")
        save(args.out, out, blocks=args.blocks or 0, steps=args.steps)


@torch.no_grad()
def vae(args):
    from diffusers import AutoencoderKL
    from PIL import Image

    net = AutoencoderKL.from_pretrained(args.vae).float()
    z = load_file(args.dit)["latents"][None]
    rgb = net.decode(z / net.config.scaling_factor + net.config.shift_factor).sample
    dist = net.encode(rgb.clamp(-1, 1)).latent_dist
    pixels = ((rgb[0] / 2 + 0.5).clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0)
    Image.fromarray(pixels.numpy()).save(args.out + ".png")
    save(args.out, {"latents": z[0], "rgb": rgb[0], "pixels": pixels,
                    "moments": torch.cat([dist.mean, dist.logvar], 1)[0]})


@torch.no_grad()
def img2img(args):
    from diffusers import ZImageImg2ImgPipeline
    from PIL import Image

    cap = load_file(args.text)["hidden"]
    pipe = pipeline(ZImageImg2ImgPipeline, lazy_transformer(args.transformer), args.vae)
    img = pipe(prompt_embeds=[cap], image=Image.open(args.image).convert("RGB"), strength=args.strength,
               guidance_scale=0.0, num_inference_steps=8, generator=torch.Generator().manual_seed(42)).images[0]
    img.save(args.out + ".png")
    save(args.out, {"pixels": torch.from_numpy(np.array(img))}, strength=args.strength)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for f, names in [(tiny, "out"), (quant, "out"), (ids, "out tokenizer"), (text, "out tokenizer encoder prompt"),
                     (dit, "out text transformer"), (vae, "out dit vae"), (img2img, "out text transformer vae image")]:
        s = sub.add_parser(f.__name__)
        s.set_defaults(run=f)
        for n in names.split():
            s.add_argument(n)
        if f is dit:
            s.add_argument("--size", type=int, default=256)
            s.add_argument("--steps", type=int, default=0)
            s.add_argument("--blocks", type=int)
        if f is img2img:
            s.add_argument("--strength", type=float, default=0.6)
    args = p.parse_args()
    torch.manual_seed(0)
    args.run(args)


if __name__ == "__main__":
    main()
