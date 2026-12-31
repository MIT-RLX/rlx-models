#!/usr/bin/env python3
"""Reference tensors for crates/rlx-sdxl, from diffusers and transformers.

    sdxl_dump_reference.py tiny OUT_DIR --headers DIR   fixtures of small random models
    sdxl_dump_reference.py real OUT MODEL.safetensors CONFIG_DIR [--prompt TEXT] [--steps N] ...

The tiny models have no stored weights: every value is a hash of the tensor's name and position
(`synth`), which the Rust tests repeat. DIR has the headers of the published single files as JSON
(`base_single.json`, `ref_single.json`: name to {"shape": ...}), from which the original names are
taken.

`real` runs one part after the other, with the weights kept in f16 and every operation in f32, so
that a published checkpoint fits in 12 GB. CONFIG_DIR is the repository's diffusers layout without
the weights.

Needs torch, diffusers >= 0.43, transformers >= 5, peft (tiny), safetensors, pillow.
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
from safetensors import safe_open
from safetensors.torch import save_file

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



UNET = dict(
    sample_size=16,
    in_channels=4,
    out_channels=4,
    down_block_types=["DownBlock2D", "CrossAttnDownBlock2D", "CrossAttnDownBlock2D"],
    up_block_types=["CrossAttnUpBlock2D", "CrossAttnUpBlock2D", "UpBlock2D"],
    block_out_channels=[8, 16, 24],
    layers_per_block=2,
    transformer_layers_per_block=[1, 1, 2],
    attention_head_dim=[1, 2, 3],
    norm_num_groups=4,
    cross_attention_dim=40,
    use_linear_projection=True,
    addition_embed_type="text_time",
    addition_time_embed_dim=4,
    projection_class_embeddings_input_dim=48,
)
REFINER = UNET | dict(
    down_block_types=["DownBlock2D", "CrossAttnDownBlock2D", "CrossAttnDownBlock2D", "DownBlock2D"],
    up_block_types=["UpBlock2D", "CrossAttnUpBlock2D", "CrossAttnUpBlock2D", "UpBlock2D"],
    block_out_channels=[8, 16, 24, 24],
    transformer_layers_per_block=1,
    attention_head_dim=[1, 2, 3, 3],
    cross_attention_dim=24,
    projection_class_embeddings_input_dim=44,
)
TEXT = dict(
    vocab_size=49408,
    hidden_size=16,
    intermediate_size=32,
    num_hidden_layers=3,
    num_attention_heads=2,
    projection_dim=16,
    hidden_act="quick_gelu",
    bos_token_id=0,
    eos_token_id=2,
    pad_token_id=1,
)
TEXT_2 = TEXT | dict(
    hidden_size=24, intermediate_size=48, num_attention_heads=3, projection_dim=24, hidden_act="gelu"
)
VAE = dict(
    in_channels=3,
    out_channels=3,
    latent_channels=4,
    layers_per_block=2,
    norm_num_groups=4,
    block_out_channels=[8, 12, 16, 16],
    down_block_types=["DownEncoderBlock2D"] * 4,
    up_block_types=["UpDecoderBlock2D"] * 4,
    act_fn="silu",
    scaling_factor=0.13025,
)
SCHEDULER = dict(
    num_train_timesteps=1000,
    beta_start=0.00085,
    beta_end=0.012,
    beta_schedule="scaled_linear",
    timestep_spacing="leading",
    steps_offset=1,
)


def published(name):
    """The name in the published files; CLIPTextModel leaves the first part out."""
    first = ("embeddings.", "encoder.", "final_layer_norm.")
    return f"text_model.{name}" if name.startswith(first) else name


def fill_text(module):
    state = {k: synth(published(k), tuple(v.shape)) for k, v in module.state_dict().items()}
    module.load_state_dict(state)
    module.eval().requires_grad_(False)
    return {published(k): list(v.shape) for k, v in state.items()}


def write_tokenizer(dir):
    """The bytes, two merges and the end tokens of CLIP's vocabulary."""
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    chars = [chr(c) for c in keep] + [chr(256 + i) for i in range(256 - len(keep))]
    merges = [("f", "o"), ("fo", "x</w>")]
    words = chars + [c + "</w>" for c in chars] + ["".join(m) for m in merges]
    vocab = {w: i for i, w in enumerate(words)} | {"<|startoftext|>": 49406, "<|endoftext|>": 49407}
    os.makedirs(dir)
    with open(f"{dir}/vocab.json", "w") as f:
        json.dump(vocab, f)
    with open(f"{dir}/merges.txt", "w") as f:
        f.write("#version: 0.2\n" + "".join(" ".join(m) + "\n" for m in merges))


def original_names(headers, wanted):
    """Shapes of the published file for the tensors that pass `wanted`."""
    with open(headers) as f:
        header = json.load(f)
    return {k: v for k, v in header.items() if k != "__metadata__" and wanted(k)}


def mapping(keys, convert):
    """Name in diffusers to name in the original file, by sending numbers through a converter."""
    keys = sorted(keys)
    ids = {k: torch.full((1, 1), float(i)) for i, k in enumerate(keys)}
    return {new: keys[int(t.flatten()[0])] for new, t in convert(ids).items()}


def names(args, unet, refiner, text_2, vae):
    from diffusers.loaders import single_file_utils as sf

    def depth(key, config):
        """Leave out what the small model does not have."""
        m = re.search(r"transformer_blocks\.(\d+)\.", key)
        if m is None:
            return True
        i = int(m.group(1))
        layers = config["transformer_layers_per_block"]
        if isinstance(layers, int):
            return i < layers
        if "input_blocks" in key:
            level = (int(key.split("input_blocks.")[1].split(".")[0]) - 1) // 3
        elif "output_blocks" in key:
            level = len(layers) - 1 - int(key.split("output_blocks.")[1].split(".")[0]) // 3
        else:
            level = -1
        return i < layers[level]

    out = {}
    for part, file, config, module in [
        ("unet", "base_single", UNET, unet),
        ("refiner", "ref_single", REFINER, refiner),
    ]:
        header = original_names(
            f"{args.headers}/{file}.json",
            lambda k: k.startswith("model.diffusion_model.") and depth(k, config),
        )
        full = config | {"addition_embed_type": "text_time"}
        out[part] = mapping(header, lambda c: sf.convert_ldm_unet_checkpoint(c, full))
        assert set(out[part]) == set(module.state_dict()), part
    header = original_names(f"{args.headers}/base_single.json", lambda k: k.startswith("first_stage_model."))
    out["vae"] = mapping(header, lambda c: sf.convert_ldm_vae_checkpoint(c, VAE))
    assert set(out["vae"]) == set(vae.state_dict())

    # The second text encoder: three layers, with the shapes of the small model.
    prefix = "conditioner.embedders.1.model."
    layers = TEXT_2["num_hidden_layers"]
    header = original_names(
        f"{args.headers}/base_single.json",
        lambda k: k.startswith(prefix)
        and (".resblocks." not in k or int(k.split(".resblocks.")[1].split(".")[0]) < layers),
    )
    small = {512: 24, 1280: 24, 3840: 72, 5120: 48, 49408: 49408, 77: 77}
    shapes = {k: [small[d] for d in v["shape"]] for k, v in header.items() if not k.endswith("logit_scale")}
    stored = {k: synth(k, tuple(s)) for k, s in shapes.items()}
    converted = sf.convert_open_clip_checkpoint(text_2, stored, prefix)
    return out, shapes, converted


CASES = [
    ("EulerDiscreteScheduler", dict(), [1, 2, 7, 30, 50]),
    ("EulerDiscreteScheduler", dict(use_karras_sigmas=True), [1, 9]),
    ("EulerDiscreteScheduler", dict(timestep_spacing="trailing"), [1, 2, 4, 8, 23]),
    ("EulerDiscreteScheduler", dict(timestep_spacing="linspace"), [1, 7, 30]),
    ("EulerDiscreteScheduler", dict(prediction_type="v_prediction"), [6]),
    (
        "EulerDiscreteScheduler",
        dict(prediction_type="v_prediction", rescale_betas_zero_snr=True, timestep_spacing="trailing"),
        [6],
    ),
    ("EulerDiscreteScheduler", dict(prediction_type="sample", timestep_spacing="trailing"), [1, 5]),
    ("EulerDiscreteScheduler", dict(beta_schedule="linear", final_sigmas_type="sigma_min"), [5]),
    ("EulerAncestralDiscreteScheduler", dict(), [1, 7]),
    ("EulerAncestralDiscreteScheduler", dict(timestep_spacing="trailing"), [1, 4]),
    ("EulerAncestralDiscreteScheduler", dict(timestep_spacing="linspace", prediction_type="v_prediction"), [7]),
    ("DPMSolverMultistepScheduler", dict(), [1, 2, 7, 25]),
    ("DPMSolverMultistepScheduler", dict(use_karras_sigmas=True), [1, 2, 7, 25]),
    ("DPMSolverMultistepScheduler", dict(timestep_spacing="linspace"), [7, 20]),
    ("DPMSolverMultistepScheduler", dict(timestep_spacing="trailing", solver_order=1), [7]),
    ("DPMSolverMultistepScheduler", dict(timestep_spacing="trailing", prediction_type="v_prediction"), [9]),
    ("DPMSolverMultistepScheduler", dict(prediction_type="sample", final_sigmas_type="sigma_min"), [5, 16]),
    ("DPMSolverMultistepScheduler", dict(euler_at_final=True, final_sigmas_type="sigma_min"), [16]),
    ("LCMScheduler", dict(clip_sample=False, set_alpha_to_one=True), [1, 2, 4, 8, 13]),
    ("LCMScheduler", dict(clip_sample=False, original_inference_steps=25, prediction_type="v_prediction"), [4]),
]


def schedulers(out):
    import diffusers

    tensors, cases = {}, []
    for name, extra, counts in CASES:
        config = {"_class_name": name} | SCHEDULER | extra
        for n in counts:
            s = getattr(diffusers, name).from_config(config)
            s.set_timesteps(n)
            assert len(s.timesteps) == n, (config, n)
            i = len(cases)
            cases.append(dict(config=config, steps=n))
            tensors[f"{i}.timesteps"] = s.timesteps.to(torch.float32)
            tensors[f"{i}.start"] = torch.tensor([float(s.init_noise_sigma)])
            x = synth("start", (16,)) * float(s.init_noise_sigma)
            rng = torch.Generator().manual_seed(i)
            path = []
            for j, t in enumerate(s.timesteps):
                y = s.scale_model_input(x, t)
                # Stands for the UNet: depends on its input and on the time.
                e = 0.7 * y + 0.3 * synth(f"out.{j}", (16,))
                kw = {} if "generator" not in s.step.__code__.co_varnames else dict(generator=rng)
                x = s.step(e, t, x, **kw).prev_sample
                path.append(x)
            tensors[f"{i}.path"] = torch.stack(path)
            s = getattr(diffusers, name).from_config(config)
            s.set_timesteps(n)
            s.set_begin_index(n // 2)
            noisy = s.add_noise(synth("start", (1, 16)), synth("noise", (1, 16)), s.timesteps[n // 2 :][:1])
            tensors[f"{i}.noisy"] = noisy[0]
    # LCM picks from the timesteps of the distillation.
    s = diffusers.LCMScheduler()
    times = []
    for n in range(1, 51):
        s.set_timesteps(n)
        times += s.timesteps.tolist()
    tensors["lcm"] = torch.tensor(times, dtype=torch.float32)
    save(f"{out}/schedulers.safetensors", tensors, cases=cases)


def lora_files(unet, text, text_2):
    """Names and shapes of LoRA files in several layouts, for a few modules of each kind."""
    linear = [
        "down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q",
        "down_blocks.2.attentions.1.transformer_blocks.1.attn2.to_k",
        "mid_block.attentions.0.transformer_blocks.1.attn2.to_out.0",
        "up_blocks.0.attentions.2.transformer_blocks.1.ff.net.0.proj",
        "up_blocks.1.attentions.1.transformer_blocks.0.ff.net.2",
        "up_blocks.1.attentions.0.proj_in",
    ]
    more = [
        "down_blocks.0.resnets.1.conv1",
        "down_blocks.0.resnets.0.time_emb_proj",
        "down_blocks.1.downsamplers.0.conv",
        "up_blocks.0.resnets.0.conv_shortcut",
        "up_blocks.1.upsamplers.0.conv",
    ]
    first = ["encoder.layers.0.self_attn.q_proj", "encoder.layers.1.mlp.fc1"]
    second = ["encoder.layers.0.self_attn.v_proj", "encoder.layers.2.self_attn.out_proj", "encoder.layers.1.mlp.fc2"]
    weights = {("unet", k): v.shape for k, v in unet.state_dict().items()}
    weights |= {("te1", published(k)): v.shape for k, v in text.state_dict().items()}
    weights |= {("te2", published(k)): v.shape for k, v in text_2.state_dict().items()}

    def shapes(part, module, rank=3):
        s = weights[part, f"{module}.weight"]
        ones = [1] * (len(s) - 2)
        return [rank, *s[1:]], [s[0], rank, *ones]

    tower = "text_model."
    files = {}
    # kohya, with the block names of diffusers
    kohya = {}
    for part, prefix, modules in [
        ("unet", "lora_unet_", linear + more),
        ("te1", "lora_te1_", [tower + m for m in first]),
        ("te2", "lora_te2_", [tower + m for m in second]),
    ]:
        for m in modules:
            down, up = shapes(part, m)
            key = prefix + m.replace(".", "_")
            kohya |= {f"{key}.lora_down.weight": down, f"{key}.lora_up.weight": up, f"{key}.alpha": []}
    files["kohya"] = kohya
    # kohya, with the block names of the original code (attention only: others are not converted)
    sgm = {
        "input_blocks_4_1_transformer_blocks_0_attn1_to_q": linear[0],
        "input_blocks_8_1_transformer_blocks_1_attn2_to_k": linear[1],
        "middle_block_1_transformer_blocks_1_attn2_to_out_0": linear[2],
        "output_blocks_2_1_transformer_blocks_1_ff_net_0_proj": linear[3],
        "output_blocks_4_1_transformer_blocks_0_ff_net_2": linear[4],
        "output_blocks_3_1_proj_in": linear[5],
    }
    original = {}
    for key, m in sgm.items():
        down, up = shapes("unet", m)
        original |= {f"lora_unet_{key}.lora_down.weight": down, f"lora_unet_{key}.lora_up.weight": up}
        original[f"lora_unet_{key}.alpha"] = []
    files["original"] = original
    # diffusers with PEFT
    peft = {}
    for part, prefix, modules in [
        ("unet", "unet.", linear + more),
        ("te1", "text_encoder.", [tower + m for m in first]),
        ("te2", "text_encoder_2.", [tower + m for m in second]),
    ]:
        for m in modules:
            down, up = shapes(part, m)
            peft |= {f"{prefix}{m}.lora_A.weight": down, f"{prefix}{m}.lora_B.weight": up}
    files["peft"] = peft
    # diffusers before PEFT
    old = {}
    for m in linear[:3]:
        down, up = shapes("unet", m)
        head, _, layer = m.rpartition(".to_")
        layer = layer.removesuffix(".0")
        old |= {f"unet.{head}.processor.to_{layer}_lora.down.weight": down}
        old |= {f"unet.{head}.processor.to_{layer}_lora.up.weight": up}
    files["old"] = old
    return files


def lora_tensors(shapes):
    return {
        k: torch.tensor(2.0) if k.endswith(".alpha") else synth(k, tuple(s)) for k, s in shapes.items()
    }


def text_loras(tensors, text, text_2):
    """Diffusers 0.43 does not find the layers of the text encoders of transformers 5, so these
    LoRAs are added by their definition, next to the layer they change."""
    for key, down in tensors.items():
        kohya = key.endswith(".lora_down.weight")
        if not (kohya or key.endswith(".lora_A.weight")) or "unet" in key.split(".")[0]:
            continue
        stem = key.removesuffix(".lora_down.weight" if kohya else ".lora_A.weight")
        up = tensors[stem + (".lora_up.weight" if kohya else ".lora_B.weight")]
        scale = 0.8 * float(tensors.get(f"{stem}.alpha", len(down))) / len(down)
        second = stem.startswith(("lora_te2_", "text_encoder_2."))
        for name, module in (text_2 if second else text).named_modules():
            name = published(name)
            if stem in (f"lora_te1_{name}".replace(".", "_"), f"lora_te2_{name}".replace(".", "_")) or (
                not kohya and stem.split(".", 1)[1] == name
            ):

                def forward(x, plain=module.forward, a=down, b=up, k=scale):
                    return plain(x) + k * torch.nn.functional.linear(torch.nn.functional.linear(x, a), b)

                module.forward = forward
                break
        else:
            raise KeyError(stem)


LORA_META = {
    "unet.r": 3,
    "unet.lora_alpha": 6,
    "unet.lora_dropout": 0.0,
    "unet.alpha_pattern": {"down_blocks.0.resnets.1.conv1": 1.5},
    "unet.rank_pattern": {},
    "unet.use_dora": False,
    "unet.use_rslora": False,
    "unet.target_modules": [],
}


def tiny(args):
    from diffusers import AutoencoderKL, UNet2DConditionModel
    from diffusers import StableDiffusionXLImg2ImgPipeline, StableDiffusionXLPipeline
    import diffusers
    from PIL import Image
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

    os.makedirs(args.out, exist_ok=True)
    schedulers(args.out)

    def parts():
        unet, refiner = UNet2DConditionModel(**UNET), UNet2DConditionModel(**REFINER)
        text = CLIPTextModel(CLIPTextConfig(**TEXT, attn_implementation="eager"))
        text_2 = CLIPTextModelWithProjection(CLIPTextConfig(**TEXT_2, attn_implementation="eager"))
        shapes = [fill(unet), fill(refiner), fill_text(text), fill_text(text_2)]
        return unet, refiner, text, text_2, shapes

    unet, refiner, text, text_2, shapes = parts()
    vae = AutoencoderKL(**VAE)
    vae_shapes = fill(vae)
    meta = lambda config, shapes: dict(config=config, shapes=shapes)

    # Text encoders, and the second one from the names of OpenCLIP.
    ids = torch.full((2, 77), 49407)
    ids[0, :5] = torch.tensor([49406, 320, 1125, 539, 49407])
    ids[1, 0], ids[1, 1:76] = 49406, torch.arange(75) * 577 % 49000
    names_, open_shapes, converted = names(args, unet, refiner, text_2, vae)
    tensors = {"ids": ids.to(torch.int32)}
    for key, model in [("1", text), ("2", text_2)]:
        o = model(ids, output_hidden_states=True)
        tensors |= {f"{key}.hidden": o.hidden_states[-2], f"{key}.skip": o.hidden_states[-3]}
        if key == "2":
            tensors["2.pooled"] = o[0]
    other = CLIPTextModelWithProjection(text_2.config).eval()
    missing = other.load_state_dict({k: v for k, v in converted.items()}, strict=False)
    assert not missing.unexpected_keys and not missing.missing_keys, missing
    o = other(ids, output_hidden_states=True)
    tensors |= {"open.hidden": o.hidden_states[-2], "open.pooled": o[0]}
    save(
        f"{args.out}/text.safetensors",
        tensors,
        one=meta(TEXT | {"model_type": "clip_text_model"}, shapes[2]),
        two=meta(TEXT_2 | {"model_type": "clip_text_model"}, shapes[3]),
        open=open_shapes,
    )

    # One call of each UNet, on sizes that do not divide by four.
    tensors = {}
    for key, model, sizes in [("base", unet, 6), ("refiner", refiner, 5)]:
        c = model.config
        x, ctx = synth("x", (1, 4, 10, 7)), synth("context", (1, 77, c.cross_attention_dim))
        pooled, times = synth("pooled", (24,))[None], torch.tensor([[80.0, 56, 3, 9, 72, 64][:sizes]])
        cond = {"text_embeds": pooled, "time_ids": times}
        for t in [981, 1]:
            tensors[f"{key}.{t}"] = model(x, t, ctx, added_cond_kwargs=cond).sample
    save(
        f"{args.out}/unet.safetensors",
        tensors,
        base=meta({"_class_name": "UNet2DConditionModel"} | UNET, shapes[0]) | {"names": names_["unet"]},
        refiner=meta({"_class_name": "UNet2DConditionModel"} | REFINER, shapes[1]) | {"names": names_["refiner"]},
    )

    # The autoencoder.
    z, rgb = synth("z", (1, 4, 5, 3)), synth("rgb", (1, 3, 40, 24)).clamp(-1, 1)
    tensors = {"decoded": vae.decode(z).sample, "moments": vae.encode(rgb).latent_dist.parameters}
    save(
        f"{args.out}/vae.safetensors",
        tensors,
        vae=meta({"_class_name": "AutoencoderKL"} | VAE, vae_shapes) | {"names": names_["vae"]},
    )

    # Whole pipelines.
    with tempfile.TemporaryDirectory() as tmp:
        write_tokenizer(f"{tmp}/t")
        tok = CLIPTokenizer.from_pretrained(f"{tmp}/t", pad_token="<|endoftext|>", model_max_length=77)
        tok_2 = CLIPTokenizer.from_pretrained(f"{tmp}/t", pad_token="!", model_max_length=77)
        with open(f"{tmp}/t/vocab.json") as f:
            vocab = f.read()
        with open(f"{tmp}/t/merges.txt") as f:
            merges = f.read()
    picture = Image.fromarray(
        np.stack(np.meshgrid(np.arange(50) * 5, np.arange(70) * 3), -1).astype(np.uint8)[..., [0, 1, 0]]
    )
    euler = dict(SCHEDULER, _class_name="EulerDiscreteScheduler")
    trailing = dict(timestep_spacing="trailing")
    cases = {
        "plain": dict(scheduler=euler, prompt="fox", steps=3, guidance=5.0),
        "negative": dict(
            scheduler=dict(euler, _class_name="DPMSolverMultistepScheduler", use_karras_sigmas=True),
            prompt="A red fox",
            prompt_2="snow",
            negative="blurry",
            negative_2="dog",
            steps=4,
            guidance=7.5,
            rescale=0.6,
            clip_skip=1,
            original=[96, 80],
            crop=[5, 11],
            target=[72, 88],
        ),
        "ancestral": dict(
            scheduler=dict(euler, _class_name="EulerAncestralDiscreteScheduler", **trailing),
            prompt="fox",
            steps=3,
            guidance=0.0,
        ),
        "lcm": dict(scheduler=dict(euler, _class_name="LCMScheduler"), prompt="fox", steps=4, guidance=1.0),
        "picture": dict(scheduler=euler, prompt="fox", steps=5, guidance=5.0, strength=0.5),
        "picture_dpm": dict(
            scheduler=dict(euler, _class_name="DPMSolverMultistepScheduler"),
            prompt="fox",
            steps=5,
            guidance=1.0,
            strength=0.7,
        ),
        "refined": dict(scheduler=euler, prompt="fox", steps=5, guidance=5.0, refiner_start=0.6),
        "refiner": dict(
            scheduler=euler, prompt="fox", negative="dog", steps=5, guidance=3.0, strength=0.5, only_refiner=True
        ),
    }
    tensors = {"source": torch.from_numpy(np.array(picture))}
    size = dict(width=56, height=80)
    for i, (name, c) in enumerate(cases.items()):
        make = lambda: getattr(diffusers, c["scheduler"]["_class_name"]).from_config(c["scheduler"])
        rng = torch.Generator().manual_seed(100 + i)
        base = dict(
            vae=vae, text_encoder=text, text_encoder_2=text_2, tokenizer=tok, tokenizer_2=tok_2, unet=unet,
            scheduler=make(), add_watermarker=False,
        )
        second = base | dict(
            text_encoder=None, tokenizer=None, unet=refiner, scheduler=make(),
            requires_aesthetics_score=True, force_zeros_for_empty_prompt=False,
        )
        call = dict(
            prompt=c["prompt"],
            prompt_2=c.get("prompt_2"),
            negative_prompt=c.get("negative"),
            negative_prompt_2=c.get("negative_2"),
            num_inference_steps=c["steps"],
            guidance_scale=c["guidance"],
            generator=rng,
        )
        if "clip_skip" in c:
            call |= dict(guidance_rescale=c["rescale"], clip_skip=c["clip_skip"])
            for key, v in [("original_size", "original"), ("target_size", "target"), ("crops_coords_top_left", "crop")]:
                call[key] = tuple(c[v][::-1])
        image = picture.resize((56, 80), Image.LANCZOS)
        with torch.no_grad():
            if c.get("only_refiner"):
                pipe = StableDiffusionXLImg2ImgPipeline(**second)
                call |= dict(image=image, strength=c["strength"])
            elif "strength" in c:
                pipe = StableDiffusionXLImg2ImgPipeline(**base)
                call |= dict(image=image, strength=c["strength"])
            else:
                pipe = StableDiffusionXLPipeline(**base)
                call |= size
            pipe.set_progress_bar_config(disable=True)
            if "refiner_start" in c:
                latents = pipe(**call, denoising_end=c["refiner_start"], output_type="latent").images
                pipe = StableDiffusionXLImg2ImgPipeline(**second)
                pipe.set_progress_bar_config(disable=True)
                call = {k: v for k, v in call.items() if k not in size}
                call |= dict(image=latents, denoising_start=c["refiner_start"])
            out = pipe(**call, output_type="np").images[0]
        tensors[name] = torch.from_numpy((out * 255).round().astype(np.uint8))
    save(f"{args.out}/pipeline.safetensors", tensors, cases=cases, vocab=vocab, merges=merges)

    # LoRAs, fused by PEFT.
    x, ctx = synth("x", (1, 4, 10, 7)), synth("context", (1, 77, 40))
    cond = {"text_embeds": synth("pooled", (24,))[None], "time_ids": torch.tensor([[80.0, 56, 3, 9, 72, 64]])}
    files = lora_files(unet, text, text_2)
    tensors = {}

    def outputs(name, unet, text, text_2):
        tensors[f"{name}.unet"] = unet(x, 981, ctx, added_cond_kwargs=cond).sample
        tensors[f"{name}.text"] = text(ids, output_hidden_states=True).hidden_states[-2]
        o = text_2(ids, output_hidden_states=True)
        tensors[f"{name}.text_2"], tensors[f"{name}.pooled"] = o.hidden_states[-2], o[0]

    outputs("none", unet, text, text_2)
    for name, shapes_ in files.items():
        unet, _, text, text_2, _ = parts()
        pipe = StableDiffusionXLPipeline(
            vae=vae, text_encoder=text, text_encoder_2=text_2, tokenizer=tok, tokenizer_2=tok_2, unet=unet,
            scheduler=diffusers.EulerDiscreteScheduler.from_config(euler), add_watermarker=False,
        )
        with tempfile.TemporaryDirectory() as tmp:
            info = {"format": "pt"}
            if name == "peft":
                note = LORA_META | {"unet.target_modules": sorted({k[5:].rsplit(".lora_", 1)[0] for k in shapes_ if k.startswith("unet.")})}
                info["lora_adapter_metadata"] = json.dumps(note)
            of_unet = {k: v for k, v in lora_tensors(shapes_).items() if "unet" in k.split(".")[0]}
            save_file(of_unet, f"{tmp}/lora.safetensors", metadata=info)
            pipe.load_lora_weights(tmp, weight_name="lora.safetensors")
            pipe.fuse_lora(lora_scale=0.8, components=["unet"])
        text_loras(lora_tensors(shapes_), text, text_2)
        outputs(name, pipe.unet, text, text_2)
    # A convolution in three parts, by its definition: one after the other.
    unet = parts()[0]
    module = unet.down_blocks[0].resnets[1].conv1
    key = "lora_unet_down_blocks_0_resnets_1_conv1"
    files["mid"] = {
        f"{key}.lora_down.weight": [3, 8, 1, 1],
        f"{key}.lora_mid.weight": [2, 3, 3, 3],
        f"{key}.lora_up.weight": [8, 2, 1, 1],
        f"{key}.alpha": [],
    }
    t = lora_tensors(files["mid"])
    plain = module.forward

    def three(x):
        y = torch.nn.functional.conv2d(x, t[f"{key}.lora_down.weight"])
        y = torch.nn.functional.conv2d(y, t[f"{key}.lora_mid.weight"], padding=1)
        return plain(x) + 0.8 * 2.0 / 3 * torch.nn.functional.conv2d(y, t[f"{key}.lora_up.weight"])

    module.forward = three
    tensors["mid.unet"] = unet(x, 981, ctx, added_cond_kwargs=cond).sample
    save(f"{args.out}/lora.safetensors", tensors, files=files, note=LORA_META)


def in_f32(unet, state):
    """Large weights stay in f16 and are widened for each use; all else is f32."""
    unet.load_state_dict(state, assign=True)
    for name, m in unet.named_modules():
        big = isinstance(m, (torch.nn.Linear, torch.nn.Conv2d)) and name != "conv_in"
        for key, p in list(m.named_parameters(recurse=False)):
            if not (big and key == "weight"):
                setattr(m, key, torch.nn.Parameter(p.float(), requires_grad=False))
        if big and isinstance(m, torch.nn.Linear):
            m.forward = lambda x, m=m: torch.nn.functional.linear(x, m.weight.float(), m.bias)
        elif big:
            m.forward = lambda x, m=m: m._conv_forward(x, m.weight.float(), m.bias)
    assert unet.dtype == torch.float32
    return unet.eval()


def merge(state, path, scale, config):
    """Add a LoRA to a state dict: in f32, then back to the type of the weight."""
    from diffusers import StableDiffusionXLPipeline

    lora, alphas = StableDiffusionXLPipeline.lora_state_dict(path, unet_config=config)
    alphas, n = alphas or {}, 0
    for key in list(lora):
        m = re.fullmatch(r"unet\.(.+?)(\.processor)?\.(lora_A|lora\.down|to_\w+_lora\.down)\.weight", key)
        if m is None:
            continue
        other = key.replace("lora_A", "lora_B").replace("lora.down", "lora.up")
        down, up = lora.pop(key).float(), lora.pop(other).float()
        module, alpha = m[1], alphas.pop(f"unet.{m[1]}.alpha", None)
        if m[3].startswith("to_"):
            module += "." + m[3].split("_lora")[0].replace("to_out", "to_out.0")
            alpha = alphas.pop(f"{key}.alpha", None)
        alpha = float(len(down) if alpha is None else alpha)
        w = state[f"{module}.weight"]
        delta = (up.flatten(1) @ down.flatten(1)).reshape(w.shape)
        state[f"{module}.weight"] = (w.float() + scale * alpha / len(down) * delta).to(w.dtype)
        n += 1
    assert n and not lora and not alphas, [*lora, *alphas][:3]
    print("merged", n, "layers")


def real(args):
    import diffusers
    from accelerate import init_empty_weights
    from diffusers.loaders import single_file_utils as sf
    from PIL import Image
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

    config = lambda part: f"{args.config}/{part}"
    file = safe_open(args.model, "pt")
    part = lambda prefix: {k: file.get_tensor(k) for k in file.keys() if k.startswith(prefix)}
    clock = time.time()

    def lap(what):
        nonlocal clock
        print(f"{what}: {time.time() - clock:.1f} s", flush=True)
        clock = time.time()

    sched_config = diffusers.EulerDiscreteScheduler.load_config(config("scheduler"))
    sched_config |= {k: v for k, v in [("timestep_spacing", args.spacing), ("use_karras_sigmas", args.karras)] if v}
    names = {
        "euler": "EulerDiscreteScheduler",
        "euler-a": "EulerAncestralDiscreteScheduler",
        "dpm++2m": "DPMSolverMultistepScheduler",
        "lcm": "LCMScheduler",
    }
    scheduler = getattr(diffusers, names[args.scheduler]).from_config(sched_config)

    # Text
    one = CLIPTextModel(CLIPTextConfig.from_pretrained(config("text_encoder"))).float().eval()
    prefix = "conditioner.embedders.0.transformer.text_model."
    state = {k.removeprefix(prefix): v for k, v in part(prefix).items() if "position_ids" not in k}
    one.load_state_dict(state)
    two = CLIPTextModelWithProjection(CLIPTextConfig.from_pretrained(config("text_encoder_2"))).float().eval()
    prefix = "conditioner.embedders.1.model."
    state = sf.convert_open_clip_checkpoint(two, part(prefix), prefix)
    result = two.load_state_dict(state, strict=False)
    assert not result.missing_keys, result
    toks = [CLIPTokenizer.from_pretrained(config(t)) for t in ("tokenizer", "tokenizer_2")]
    pipe_class = diffusers.StableDiffusionXLImg2ImgPipeline if args.image else diffusers.StableDiffusionXLPipeline
    pipe = pipe_class(None, one, two, *toks, None, scheduler, add_watermarker=False)
    lap("loaded the text encoders")
    guided = args.guidance > 1
    embeds = pipe.encode_prompt(
        args.prompt, do_classifier_free_guidance=guided, negative_prompt=args.negative, device="cpu"
    )
    lap("encoded the text")
    tensors = {}
    for i, t in enumerate(toks):
        ids = t([args.prompt, args.negative or ""], padding="max_length", max_length=77, truncation=True)
        tensors[f"ids.{i + 1}"] = torch.tensor(ids["input_ids"], dtype=torch.int32)
    for key, e in zip(["positive", "negative", "pooled", "negative_pooled"], embeds):
        if e is not None:
            tensors[key] = e[0]
    del one, two, pipe, state

    # UNet and autoencoder
    unet_config = diffusers.UNet2DConditionModel.load_config(config("unet"))
    with init_empty_weights():
        unet = diffusers.UNet2DConditionModel.from_config(unet_config)
    state = sf.convert_ldm_unet_checkpoint(part("model.diffusion_model."), unet_config)
    for lora in args.lora:
        path, _, scale = lora.partition("=")
        merge(state, path, float(scale or 1), unet.config)
    unet = in_f32(unet, state)
    vae_config = diffusers.AutoencoderKL.load_config(config("vae"))
    vae = diffusers.AutoencoderKL.from_config(vae_config).float().eval()
    if args.vae:
        with safe_open(args.vae, "pt") as f:
            state = {f"first_stage_model.{k}": f.get_tensor(k) for k in f.keys()}
    else:
        state = part("first_stage_model.")
    vae.load_state_dict({k: v.float() for k, v in sf.convert_ldm_vae_checkpoint(state, vae_config).items()})
    vae.config.force_upcast = False
    del state
    lap("loaded the UNet and the autoencoder")

    plain, calls = unet.forward, []

    def noted(x, t, **kw):
        out = plain(x, t, **kw)
        if not calls:
            tensors["first.in"], tensors["first.out"] = x[-1], out[0][-1]
            tensors["first.time"] = torch.tensor([float(t)])
        calls.append(x.shape[0])
        lap(f"UNet call {len(calls)} on {x.shape[0]}")
        return out

    unet.forward = noted
    pipe = pipe_class(vae, None, None, None, None, unet, scheduler, add_watermarker=False)
    pipe.set_progress_bar_config(disable=True)
    keys = ["prompt_embeds", "negative_prompt_embeds", "pooled_prompt_embeds", "negative_pooled_prompt_embeds"]
    call = dict(zip(keys, embeds)) | dict(
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        generator=torch.Generator().manual_seed(args.seed),
        output_type="latent",
    )
    if args.image:
        image = Image.open(args.image).convert("RGB").resize((args.width, args.height), Image.LANCZOS)
        call |= dict(image=image, strength=args.strength)
        rgb = torch.from_numpy(np.array(image)).permute(2, 0, 1)[None].float() / 255 * 2 - 1
        tensors["moments"] = vae.encode(rgb).latent_dist.parameters[0]
    else:
        call |= dict(width=args.width, height=args.height)
    latents = pipe(**call).images
    tensors["latents"] = latents[0]
    lap("all steps")
    out = vae.decode(latents / vae.config.scaling_factor).sample[0]
    lap("decoded")
    tensors["decoded"] = out
    pixels = ((out / 2 + 0.5).clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).contiguous()
    Image.fromarray(pixels.numpy()).save(args.out + ".png")
    save(args.out, tensors, args={k: v for k, v in vars(args).items() if k != "run"})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("tiny")
    q.add_argument("out")
    q.add_argument("--headers", required=True)
    q.set_defaults(run=tiny)
    q = sub.add_parser("real")
    q.add_argument("out")
    q.add_argument("model")
    q.add_argument("config")
    q.add_argument("--prompt", default="a red fox sitting in fresh snow, morning light, photograph")
    q.add_argument("--negative")
    q.add_argument("--width", type=int, default=1024)
    q.add_argument("--height", type=int, default=1024)
    q.add_argument("--steps", type=int, default=20)
    q.add_argument("--guidance", type=float, default=5.0)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--scheduler", default="euler")
    q.add_argument("--spacing")
    q.add_argument("--karras", action="store_true")
    q.add_argument("--lora", action="append", default=[], help="FILE or FILE=SCALE")
    q.add_argument("--vae")
    q.add_argument("--image")
    q.add_argument("--strength", type=float, default=0.3)
    q.set_defaults(run=real)
    args = p.parse_args()
    with torch.no_grad():
        args.run(args)


if __name__ == "__main__":
    main()
