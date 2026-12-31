#!/usr/bin/env python3
# RLX — versatile ML compiler + runtime.
# Copyright (C) 2026 RLX contributors.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, version 3.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.
"""Reference values for crates/rlx-muse-glimmer, from transformers.

  fixtures OUT --templates DIR10 DIR15
      Tiny random models of both releases with their results, chat templates and preprocessing.
      DIR10 and DIR15 hold chat_template.jinja of the two repositories.
  vision MMPROJ.gguf PICTURE OUT.safetensors [--max-tokens N] [--video]
      The real encoder on a picture, one layer in memory at a time. With --video the picture and
      its mirror image are the two frames of a video.
  text MODEL.gguf OUT.safetensors --ids 1,2,3 | --embeds FILE [--at 0,2]
      The real language model, or its first layers in a file cut to them, one layer in memory at
      a time.

Needs torch, transformers (5.27 or later), safetensors, gguf, pillow and torchvision.

transformers 5.27.1 implements 1.0 only. The two differences of the 1.5 encoder are added here as
in sglang (PR 59492) and llama.cpp (PR 35153): the position table is read at (row, column), and
the patches of videos are averaged 2 x 2 before the pixel shuffle.
"""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from transformers.models.muse_glimmer import modeling_muse_glimmer as M
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig
from transformers.vision_utils import get_vision_interpolation_indices_and_weights

torch.set_grad_enabled(False)


def places(embedder, grid, row_column):
    order = grid if row_column else grid[:, [0, 2, 1]]
    index, weight = get_vision_interpolation_indices_and_weights(
        order,
        num_grid_per_side=embedder.num_grid_per_side,
        mode="bilinear",
        align_corners=False,
        spatial_merge_size=1,
        padding="zeros",
        kwargs={},
    )
    return (embedder.position_embedding_table(index) * weight[:, :, None]).sum(1)


class Vision15(M.MuseGlimmerVisionModel):
    """The encoder of 1.5."""

    pool = 1

    def __init__(self, config):
        super().__init__(config)
        embedder = self.patch_embedder

        def forward(pixel_values, grid_thw=None, **kwargs):
            return embedder.patch_embedding(pixel_values) + places(embedder, grid_thw, True)

        embedder.forward = forward

    def pixel_shuffle(self, x, grid, **kwargs):
        if self.pool == 1:
            return super().pixel_shuffle(x, grid, **kwargs)
        t, h, w = grid[0].tolist()
        p = self.pool
        x = x.view(t, h // p, p, w // p, p, -1).mean((2, 4)).flatten(0, 2)
        return super().pixel_shuffle(x, torch.tensor([[t, h // p, w // p]]), **kwargs)


def tiny_config(new, vocab, window):
    vision = {
        "hidden_size": 24, "intermediate_size": 32, "num_attention_heads": 2,
        "num_hidden_layers": 5, "patch_size": 2, "pos_emb_height": 4, "pos_emb_width": 4,
        "patch_temporal": 2, "merge_size": 2, "layer_norm_eps": 1e-5, "hidden_act": "gelu",
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "axial"},
    }  # fmt: skip
    text = {
        "vocab_size": vocab, "hidden_size": 24, "intermediate_size": 40, "num_hidden_layers": 5,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
        "sliding_window": window, "max_position_embeddings": 4096, "pad_token_id": None,
        "bos_token_id": None, "eos_token_id": None,
        "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
    }  # fmt: skip
    if new:
        # The order in the published files; that of the defaults counts from the last layer.
        slides = [True, True, True, False, True]
        text["layer_types"] = ["sliding_attention" if s else "full_attention" for s in slides]
        text["layer_rope_theta"] = [500000.0 if s else 0 for s in slides]
    config = MuseGlimmerConfig(
        text_config=text, vision_config=vision, out_hidden_size=96, projector_hidden_size=28,
        image_token_id=vocab - 1, video_token_id=vocab - 2,
    )  # fmt: skip
    config._attn_implementation = "eager"
    return config


def tiny_model(new, vocab, window, seed):
    torch.manual_seed(seed)
    config = tiny_config(new, vocab, window)
    model = M.MuseGlimmerForConditionalGeneration(config).eval()
    if new:
        model.model.vision_tower = Vision15(config.vision_config).eval()
    for name, p in model.named_parameters():
        # The decoder's norms hold their factors less one; its last norm and LayerNorms do not.
        zero = "layernorm" in name or name.endswith("bias")
        one = p.ndim == 1 and not zero
        # Attention and activations are far from linear with these sizes.
        p.copy_(torch.randn_like(p) * (0.2 if p.ndim == 1 else 2.5 / p.shape[-1] ** 0.5) + one)
        if new:
            p.copy_(p.bfloat16().float())
    # The configuration as the repositories have it.
    out = json.loads(config.to_json_string(use_diff=False))
    if new:
        out["vision_config"] |= {"use_ij_pos_encoding": True, "video_compression_ratio": 4}
    out["vision_config"]["rope_parameters"]["rope_type"] = "default"
    return model, out


def unpermute(x, heads):
    """From the rotary layout of transformers to that of GGUF, for a weight or a bias."""
    head = x.shape[0] // heads
    return x.view(heads, 2, head // 2, *x.shape[1:]).transpose(1, 2).reshape(x.shape)


def gguf_bytes(model, config, new, vision, tmp):
    """The model as llama.cpp's converter writes it, without a vocabulary."""
    import gguf

    v, t = config["vision_config"], config["text_config"]
    w = gguf.GGUFWriter(tmp, "clip" if vision else "muse-glimmer")
    state = {k.removeprefix("model."): x.float() for k, x in model.state_dict().items()}
    out = {}
    if vision:
        w.add_string("clip.vision.projector_type", "muse-glimmer-1.5" if new else "muse-glimmer")
        w.add_uint32("clip.vision.spatial_merge_size", 2)
        w.add_uint32("clip.vision.embedding_length", v["hidden_size"])
        w.add_uint32("clip.vision.feed_forward_length", v["intermediate_size"])
        w.add_uint32("clip.vision.attention.head_count", v["num_attention_heads"])
        w.add_uint32("clip.vision.block_count", v["num_hidden_layers"])
        w.add_uint32("clip.vision.patch_size", v["patch_size"])
        w.add_uint32("clip.vision.projection_dim", t["hidden_size"])
        w.add_float32("clip.vision.attention.layer_norm_epsilon", v["layer_norm_eps"])
        w.add_array("clip.vision.image_mean", [0.5] * 3)
        w.add_array("clip.vision.image_std", [0.5] * 3)
        parts = {"attn.q_proj": "attn_q", "attn.k_proj": "attn_k", "attn.v_proj": "attn_v",
                 "attn.proj": "attn_out", "mlp.fc1": "ffn_up", "mlp.fc2": "ffn_down",
                 "norm1": "ln1", "norm2": "ln2"}  # fmt: skip
        tower = "vision_tower."
        embed = state[tower + "patch_embedder.patch_embedding.weight"]
        p = v["patch_size"]
        slabs = embed.view(-1, 2, 3, p, p)
        out["v.patch_embd.weight"] = slabs[:, 0]
        out["v.patch_embd.weight.1"] = slabs[:, 1]
        out["v.position_embd.weight"] = state[tower + "patch_embedder.position_embedding_table.weight"]
        for kind in ("weight", "bias"):
            out[f"v.pre_ln.{kind}"] = state[f"{tower}ln_pre.{kind}"]
            out[f"v.post_ln.{kind}"] = state[f"{tower}ln_post.{kind}"]
            for i in range(v["num_hidden_layers"]):
                for ours, theirs in parts.items():
                    x = state[f"{tower}layers.{i}.{ours}.{kind}"]
                    if ours in ("attn.q_proj", "attn.k_proj"):
                        x = unpermute(x, v["num_attention_heads"])
                    out[f"v.blk.{i}.{theirs}.{kind}"] = x
        for i, name in enumerate(("vision_adapter.fc1", "vision_adapter.fc2", "vision_projection")):
            out[f"mm.{i}.weight"] = state[name + ".weight"]
    else:
        w.add_block_count(t["num_hidden_layers"])
        w.add_embedding_length(t["hidden_size"])
        w.add_feed_forward_length(t["intermediate_size"])
        w.add_head_count(t["num_attention_heads"])
        w.add_head_count_kv(t["num_key_value_heads"])
        w.add_key_length(t["head_dim"])
        w.add_value_length(t["head_dim"])
        w.add_context_length(t["max_position_embeddings"])
        w.add_rope_freq_base(500000.0)
        w.add_layer_norm_rms_eps(t["rms_norm_eps"])
        w.add_sliding_window(t["sliding_window"])
        w.add_array("muse-glimmer.attention.sliding_window_pattern",
                    [k == "sliding_attention" for k in t["layer_types"]])  # fmt: skip
        w.add_final_logit_softcapping(t["final_logit_softcapping"])
        w.add_logit_scale(t["output_multiplier"])
        parts = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k",
                 "self_attn.v_proj": "attn_v", "self_attn.gate_proj": "attn_gate",
                 "self_attn.o_proj": "attn_output", "mlp.gate_proj": "ffn_gate",
                 "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down",
                 "input_layernorm": "attn_norm", "post_attention_layernorm": "post_attention_norm",
                 "pre_feedforward_layernorm": "ffn_norm",
                 "post_feedforward_layernorm": "post_ffw_norm"}  # fmt: skip
        out["token_embd.weight"] = state["language_model.embed_tokens.weight"]
        out["output_norm.weight"] = state["language_model.norm.weight"]
        out["output.weight"] = state["lm_head.weight"]
        for i in range(t["num_hidden_layers"]):
            for ours, theirs in parts.items():
                x = state[f"language_model.layers.{i}.{ours}.weight"]
                heads = {"attn_q": "num_attention_heads", "attn_k": "num_key_value_heads"}
                if theirs in heads:
                    x = unpermute(x, t[heads[theirs]])
                out[f"blk.{i}.{theirs}.weight"] = x + 1 if "layernorm" in ours else x
            out[f"blk.{i}.attn_q_norm.weight"] = torch.full((t["head_dim"],), t["qk_scale_factor"])
            out[f"blk.{i}.attn_k_norm.weight"] = torch.ones(t["head_dim"])
    for name, x in out.items():
        x = x.contiguous().numpy()
        kind = gguf.GGMLQuantizationType.BF16
        if x.ndim == 2 and "position" not in name:
            w.add_tensor(name, gguf.quants.quantize(x, kind), raw_dtype=kind)
        else:
            w.add_tensor(name, x)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return torch.from_numpy(np.fromfile(tmp, dtype=np.uint8))


def encode(model, patches, grid, pool=1):
    tower = model.model.vision_tower
    tower.pool = pool
    out = tower(pixel_values=patches, grid_thw=torch.tensor([grid]), return_dict=True)
    features = model.model.vision_projection(model.model.vision_adapter(out.last_hidden_state))
    tower.pool = 1
    return model.model.perception_emb_norm(features)


CONVERSATIONS = [
    [{"role": "user", "content": "Hi <|patch|> <image> é 日本 \U0001f600"}],
    [
        {"role": "system", "content": "Be brief.\nReasoning effort: low"},
        {"role": "user", "content": [
            {"type": "text", "text": "Look: "}, {"type": "image"}, {"type": "video"},
            {"type": "text", "text": " what?"}]},
    ],
    [
        {"role": "system", "content": "Use tools."},
        {"role": "user", "content": "Weather in \"Oslo\" & <Rome>?"},
        {"role": "assistant", "content": "", "reasoning_content": "Two calls.", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "geo.weather", "arguments": {
                "city": "Oslo", "days": 2, "exact": True, "x": None, "list": [1, "a"]}}},
            {"id": "c2", "type": "function", "function": {"name": "now", "arguments": {}}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "4 °C"},
        {"role": "tool", "name": "now", "content": "12:00"},
        {"role": "assistant", "content": "Cold.", "reasoning_content": "Done."},
        {"role": "user", "content": "Thanks"},
    ],
]  # fmt: skip
TOOLS = [
    {"type": "function", "function": {"name": "geo.weather", "description": "The weather <now>",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"},
            "days": {"type": "integer"}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "now", "description": "Time é",
        "parameters": {"type": "object", "properties": {}}}},
]  # fmt: skip


def render_all(template, new):
    from transformers.utils.chat_template_utils import render_jinja_template

    out = []
    effort = "reasoning_effort" if new else "reasoning_strength"
    for i, messages in enumerate(CONVERSATIONS):
        for level in (None, "medium"):
            extra = {"current_date": "2026-03-04"} | ({effort: level} if level else {})
            tools = TOOLS if i == 2 else None
            text, _ = render_jinja_template(
                [messages], tools=tools, chat_template=template, add_generation_prompt=True,
                bos_token="<|begin_of_text|>", eos_token="<|end_of_text|>", **extra)  # fmt: skip
            out.append({"messages": messages, "tools": tools or [], "effort": level, "text": text[0]})
    return out


def preprocessing(out):
    from transformers.models.muse_glimmer import image_processing_muse_glimmer as I
    from transformers.models.muse_glimmer import video_processing_muse_glimmer as V
    from transformers.video_utils import VideoMetadata

    rng = np.random.default_rng(5)
    fits = []
    for k in range(400):
        unit, limit = [(28, 4096), (28, 144), (56, 256), (28, 30)][k % 4]
        if k % 3 == 0:
            h = w = int(rng.integers(1, 3000))
        else:
            h, w = (int(x) for x in np.exp(rng.uniform(0, 9, 2)))
            h, w = max(h, 1), max(w, 1)
        a, b = I.smart_resize(h, w, unit, limit)
        fits.append([h, w, unit, limit, a // unit, b // unit])
    old = V.MuseGlimmerVideoProcessor()
    samples = []
    for k in range(200):
        total = int(np.exp(rng.uniform(0, 10)))
        fps = [24.0, 30.0, 29.97, 1.0, 2.0, 60.0][k % 6]
        meta = VideoMetadata(total_num_frames=total, fps=fps)
        samples.append([10, total, fps, old.sample_frames(meta, 2).tolist()])
        n = min(max(2, int(total * 2.0 / fps)), 600, total)
        n = max(2, n // 2 * 2)
        at = torch.linspace(0, total - 1, n, dtype=torch.float64).long().tolist()
        samples.append([15, total, fps, at])
    # Long lists would make the file large: keep a checksum of each.
    for s in samples:
        s[3] = [len(s[3]), sum((i + 1) * x for i, x in enumerate(s[3])) % 1000003]
    for name, (h, w), limit in (("small", (23, 45), 6), ("large", (97, 61), 6), ("same", (28, 56), 6)):
        rgb = torch.from_numpy(rng.integers(0, 256, (3, h, w), dtype=np.uint8))
        patches = I.MuseGlimmerImageProcessor()(rgb, max_image_tokens=limit, return_tensors="pt")
        out[f"picture.{name}"] = rgb.permute(1, 2, 0).contiguous()
        out[f"picture.{name}.grid"] = patches["image_grid_thw"][0].int()
        # Rows of a few patches, in the 8 bits they come from.
        values = patches["pixel_values"] * 127.5 + 127.5
        assert (values - values.round()).abs().max() < 1e-3
        out[f"picture.{name}.patches"] = values.round().byte()[:, : 3 * 14 * 14].contiguous()
    return {"fit": fits, "sample": samples}


def byte_tokenizer():
    """A tokenizer of single bytes and the special tokens."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    words = Tokenizer(models.BPE({c: i for i, c in enumerate(alphabet)}, []))
    words.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    words.decoder = decoders.ByteLevel()
    special = ["<|begin_of_text|>", "<|end_of_text|>", "<|eom|>", "<|eot|>", "<|start|>",
               "<|message|>", "<|image_start|>", "<|image_end|>", "<|vid_start|>", "<|vid_end|>",
               "<|vid_frame_separator|>", "<|video|>", "<|patch|>"]  # fmt: skip
    words.add_special_tokens(special)
    return words


def fixtures(args):
    from transformers import PreTrainedTokenizerFast
    from transformers.models.muse_glimmer.image_processing_muse_glimmer import MuseGlimmerImageProcessor
    from transformers.models.muse_glimmer.processing_muse_glimmer import MuseGlimmerProcessor
    from transformers.models.muse_glimmer.video_processing_muse_glimmer import MuseGlimmerVideoProcessor

    words = byte_tokenizer()
    vocab = words.get_vocab_size()
    common = {}
    notes = {"preprocess": preprocessing(common), "tokenizer": words.to_str()}
    for new, folder in zip((False, True), args.templates):
        name = "15" if new else "10"
        template = open(f"{folder}/chat_template.jinja").read()
        window = 5 if new else 100
        model, config = tiny_model(new, vocab, window, 7 + new)
        # Without the lists the defaults apply, in one of the two.
        if not new:
            for key in ("layer_types", "layer_rope_theta"):
                del config["text_config"][key]
            del config["vision_config"]["layer_types"]
        weights = {k: v.bfloat16() if new else v for k, v in model.state_dict().items()}
        weights = {k: v.contiguous().clone() for k, v in weights.items()}
        save_file(weights, f"{args.out}/tiny{name}.safetensors", {"config": json.dumps(config)})

        for h, w in ((4, 6), (10, 6), (6, 14)):
            x = torch.randn(h * w, 24)
            common[f"{name}.patches.{h}x{w}"] = x
            common[f"{name}.tokens.{h}x{w}"] = encode(model, x, [1, h, w])
        # Two moments in one call: transformers must agree that they do not see each other.
        x = torch.randn(2 * 8 * 12, 24)
        common[f"{name}.patches.video"] = x
        common[f"{name}.tokens.video"] = encode(model, x, [2, 8, 12], 2 if new else 1)

        ids = torch.randint(0, vocab - 13, (300,))
        logits = model(input_ids=ids[None], use_cache=False).logits[0]
        at = [0, 1, 4, 5, 63, 64, 65, 127, 200, 255, 256, 257, 299]
        common[f"{name}.ids"] = ids.int()
        common[f"{name}.at"] = torch.tensor(at).int()
        common[f"{name}.logits"] = logits[at]

        # A conversation about a picture and a video, answered greedily.
        eot = words.token_to_id("<|eot|>")
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=words, bos_token="<|begin_of_text|>")
        pool = 2 if new else 1
        images = MuseGlimmerImageProcessor(patch_size=2, max_image_tokens=30)
        moving = MuseGlimmerVideoProcessor(patch_size=2, max_video_frame_tokens=12)
        if new:
            # Frames are fitted in blocks of 2 x 2 tokens, and each block is one token.
            resize = moving.resize
            moving.resize = lambda x, merge_size, **k: resize(x, merge_size=merge_size * 2, **k)
        processor = MuseGlimmerProcessor(images, moving, tokenizer, chat_template=template)
        rng = np.random.default_rng(3 + new)
        picture = torch.from_numpy(rng.integers(0, 256, (3, 23, 31), dtype=np.uint8))
        frames = torch.from_numpy(rng.integers(0, 256, (6, 3, 13, 21), dtype=np.uint8))
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "video"}, {"type": "text", "text": "What?"}]}]  # fmt: skip
        text = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False,
                                             current_date="2026-03-04")  # fmt: skip
        if new:
            # One <|video|> for each block instead of each token.
            plain = processor.replace_video_token

            def fewer(inputs, video_idx, **k):
                grid = inputs["video_grid_thw"].clone()
                inputs = {**inputs, "video_grid_thw": grid // torch.tensor([1, 2, 2])}
                return plain(inputs, video_idx, **k)

            processor.replace_video_token = fewer
        batch = processor(text=[text], images=[picture], videos=[frames], return_tensors="pt",
                          add_special_tokens=False, do_sample_frames=True,
                          return_metadata=True,
                          video_metadata=[{"total_num_frames": 6, "fps": 4.0}])  # fmt: skip
        ids = batch["input_ids"][0]
        x = model.get_input_embeddings()(ids)
        image = encode(model, batch["pixel_values"], batch["image_grid_thw"][0].tolist())
        video = encode(model, batch["pixel_values_videos"], batch["video_grid_thw"][0].tolist(), pool)
        x[ids == vocab - 1] = image
        x[ids == vocab - 2] = video
        answer = []
        for _ in range(24):
            logits = model.model.language_model(inputs_embeds=x[None], use_cache=False)
            logits = model.lm_head(logits.last_hidden_state[0, -1]) * config["text_config"]["output_multiplier"]
            best = logits.argmax()
            answer.append(int(best))
            if answer[-1] in (eot, words.token_to_id("<|end_of_text|>")):
                break
            x = torch.cat([x, model.get_input_embeddings()(best[None])])
        common[f"{name}.chat.picture"] = picture.permute(1, 2, 0).contiguous()
        common[f"{name}.chat.frames"] = frames.permute(0, 2, 3, 1).contiguous()
        common[f"{name}.chat.ids"] = ids.int()
        common[f"{name}.chat.answer"] = torch.tensor(answer).int()
        notes[name] = {"template": template, "rendered": render_all(template, new)}
        if new:
            tmp = f"{args.out}/tmp.gguf"
            common["15.text.gguf"] = gguf_bytes(model, config, new, False, tmp)
            common["15.mmproj.gguf"] = gguf_bytes(model, config, new, True, tmp)
            os.remove(tmp)
    save_file(common, f"{args.out}/reference.safetensors", {"notes": json.dumps(notes)})
    for name in ("tiny10", "tiny15", "reference"):
        os.chmod(f"{args.out}/{name}.safetensors", 0o644)


class Tensors:
    """Tensors of a GGUF file under the names of transformers, in f32."""

    def __init__(self, path):
        import gguf

        self.reader = gguf.GGUFReader(path)
        self.at = {t.name: t for t in self.reader.tensors}
        self.dequantize = gguf.quants.dequantize

    def get(self, name, some=slice(None)):
        t = self.at[name]
        rows = t.data[some]
        if rows.ndim < 2:
            return torch.from_numpy(np.array(self.dequantize(rows, t.tensor_type), dtype=np.float32))
        with ThreadPoolExecutor(6) as pool:
            parts = pool.map(lambda r: self.dequantize(r, t.tensor_type), np.array_split(rows, 6))
            return torch.from_numpy(np.concatenate(list(parts)).astype(np.float32))


def permute(x, heads):
    """From the rotary layout of GGUF to that of transformers."""
    head = x.shape[0] // heads
    return x.view(heads, head // 2, 2, *x.shape[1:]).transpose(1, 2).reshape(x.shape)


def put(module, state):
    module.load_state_dict(state, strict=True, assign=True)


def vision(args):
    from PIL import Image
    from transformers.models.muse_glimmer.image_processing_muse_glimmer import MuseGlimmerImageProcessor
    from transformers.vision_utils import get_vision_cu_seqlens, get_vision_position_ids
    from transformers.vision_utils import get_vision_window_index

    t = Tensors(args.mmproj)
    kind = torch.float64 if args.double else torch.float32
    read = t.get
    t.get = lambda name: read(name).to(kind)
    new = "v.patch_embd.weight.1" in t.at
    config = MuseGlimmerConfig()
    config._attn_implementation = "sdpa"
    c = config.vision_config
    c._attn_implementation = "sdpa"
    pool = 2 if args.video else 1
    rgb = torch.from_numpy(np.array(Image.open(args.picture).convert("RGB"))).permute(2, 0, 1)
    process = MuseGlimmerImageProcessor()

    def cut(x):
        if args.video:
            x = process.resize(x[None], 14, 4, args.max_tokens, 1)[0]
        return process(x, max_image_tokens=args.max_tokens, do_resize=not args.video, return_tensors="pt")

    batch = cut(rgb)
    x, grid = batch["pixel_values"], batch["image_grid_thw"]
    if args.video:
        x = torch.cat([x[:, :588], cut(rgb.flip(2))["pixel_values"][:, :588]], 1)
    out = {"patches": x, "grid": grid[0].int()}
    first = t.get("v.patch_embd.weight").flatten(1)
    second = t.get("v.patch_embd.weight.1").flatten(1) if new else first * 0
    embedder = torch.nn.Module()
    embedder.position_embedding_table = torch.nn.Embedding(1024, 1536)
    embedder.position_embedding_table.weight.data = read("v.position_embd.weight")
    embedder.num_grid_per_side = 32
    x = x.to(kind) @ torch.cat([first, second], 1).T + places(embedder, grid, new).to(kind)

    def norm(x, name):
        weight, bias = (t.get(f"{name}.{k}") for k in ("weight", "bias"))
        return torch.nn.functional.layer_norm(x, (1536,), weight, bias, c.layer_norm_eps)

    x = norm(x, "v.pre_ln")
    order, windows = get_vision_window_index(
        grid, spatial_merge_size=1, window_size=32 * 14, patch_size=14, kwargs={})
    x = x[order]
    at = (get_vision_position_ids(grid, spatial_merge_size=1, kwargs={}).flip(-1) + 1)[order]
    c.rope_parameters = {"rope_theta": 10000.0, "rope_type": "axial"}
    tables = tuple(v.to(kind) for v in M.MuseGlimmerVisionRotaryEmbedding(c)(x, at))
    whole = get_vision_cu_seqlens(grid, kwargs={})
    layer = M.MuseGlimmerVisionEncoderLayer(c).eval()
    parts = {"attn.q_proj": "attn_q", "attn.k_proj": "attn_k", "attn.v_proj": "attn_v",
             "attn.proj": "attn_out", "mlp.fc1": "ffn_up", "mlp.fc2": "ffn_down",
             "norm1": "ln1", "norm2": "ln2"}  # fmt: skip
    for i, reach in enumerate(c.layer_types):
        state = {}
        for ours, theirs in parts.items():
            for k in ("weight", "bias"):
                w = t.get(f"v.blk.{i}.{theirs}.{k}")
                state[f"{ours}.{k}"] = permute(w, 16) if theirs in ("attn_q", "attn_k") else w
        put(layer, state)
        x = layer(x, whole if reach == "full_attention" else windows, tables)
        print(i, reach, float(x.std()), file=sys.stderr, flush=True)
    x = norm(x[torch.argsort(order)], "v.post_ln")
    _, h, w = grid[0].tolist()
    if args.video and new:
        x = x.view(h // pool, pool, w // pool, pool, -1).mean((1, 3)).flatten(0, 1)
        h, w = h // pool, w // pool
    index = M.get_vision_pixel_shuffle_index(torch.tensor([[1, h, w]]), 2)
    x = x[index].view(-1, 4, 1536).permute(0, 2, 1).reshape(-1, 6144)
    x = torch.nn.functional.gelu(x @ t.get("mm.0.weight").T)
    x = torch.nn.functional.gelu(x @ t.get("mm.1.weight").T)
    x = x @ t.get("mm.2.weight").T
    out["tokens"] = (x / (x.pow(2).mean(-1, keepdim=True) + 1e-5).sqrt()).float()
    save_file({k: v.contiguous() for k, v in out.items()}, args.out)


def text(args):
    t = Tensors(args.model)
    config = MuseGlimmerConfig().text_config
    config._attn_implementation = "sdpa"
    ids = [int(i) for i in args.ids.split(",")] if args.ids else []
    if args.embeds:
        x = load_file(args.embeds)["embeds"]
    else:
        x = t.get("token_embd.weight", ids)
        x = x / (x.pow(2).mean(-1, keepdim=True) + 1e-5).sqrt()
    n = len(x)
    at = torch.arange(n)
    # The default of transformers is not that of the published files.
    theta = float(t.reader.fields["muse-glimmer.rope.freq_base"].contents())
    config.rope_parameters = {"rope_theta": theta, "rope_type": "default"}
    tables = M.MuseGlimmerTextRotaryEmbedding(config)(x[None], at[None])
    far = torch.tril(torch.ones(n, n, dtype=torch.bool))
    near = far & (at[:, None] - at[None] < config.sliding_window)
    parts = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k",
             "self_attn.v_proj": "attn_v", "self_attn.gate_proj": "attn_gate",
             "self_attn.o_proj": "attn_output", "mlp.gate_proj": "ffn_gate",
             "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down",
             "input_layernorm": "attn_norm", "post_attention_layernorm": "post_attention_norm",
             "pre_feedforward_layernorm": "ffn_norm",
             "post_feedforward_layernorm": "post_ffw_norm"}  # fmt: skip
    x = x[None]
    count = 1 + max(int(k.split(".")[1]) for k in t.at if k.startswith("blk."))
    for i in range(count):
        with torch.device("meta"):
            layer = M.MuseGlimmerTextDecoderLayer(config, i).eval()
        state = {}
        for ours, theirs in parts.items():
            w = t.get(f"blk.{i}.{theirs}.weight")
            if theirs in ("attn_q", "attn_k"):
                w = permute(w, 32 if theirs == "attn_q" else 2)
            state[f"{ours}.weight"] = w - 1 if "layernorm" in ours else w
        put(layer, state)
        sliding = config.layer_types[i] == "sliding_attention"
        x = layer(x, tables if sliding else None, (near if sliding else far)[None, None])
        print(i, float(x.std()), file=sys.stderr, flush=True)
    rows = sorted(int(i) for i in args.at.split(",")) if args.at else list(range(max(0, n - 4), n))
    x = x[0, rows]
    x = x / (x.pow(2).mean(-1, keepdim=True) + 1e-5).sqrt() * t.get("output_norm.weight")
    vocab = len(t.at["output.weight"].data)
    parts = [x @ t.get("output.weight", slice(a, a + 8192)).T for a in range(0, vocab, 8192)]
    x = torch.tanh(torch.cat(parts, 1) * config.output_multiplier / 20) * 20
    out = {"ids": torch.tensor(ids).int(), "at": torch.tensor(rows).int(), "logits": x.contiguous()}
    save_file(out, args.out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="what", required=True)
    f = s.add_parser("fixtures")
    f.add_argument("out")
    f.add_argument("--templates", nargs=2, required=True)
    v = s.add_parser("vision")
    v.add_argument("mmproj")
    v.add_argument("picture")
    v.add_argument("out")
    v.add_argument("--max-tokens", type=int, default=4096)
    v.add_argument("--video", action="store_true")
    v.add_argument("--double", action="store_true", help="compute in 64-bit floats")
    t = s.add_parser("text")
    t.add_argument("model")
    t.add_argument("out")
    t.add_argument("--ids")
    t.add_argument("--embeds")
    t.add_argument("--at", help="positions whose logits are kept; default: the last four")
    args = p.parse_args()
    {"fixtures": fixtures, "vision": vision, "text": text}[args.what](args)


if __name__ == "__main__":
    main()
