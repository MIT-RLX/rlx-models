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
# along with this program. If not, see <https:#www.gnu.org/licenses/>.

"""Reference values for rlx-phonon.

    python scripts/phonon_dump_reference.py tiny crates/rlx-phonon/tests/fixtures
    python scripts/phonon_dump_reference.py real CHECKPOINT_DIR reference.safetensors
    python scripts/phonon_dump_reference.py text reference.safetensors   # more text cases
    python scripts/phonon_dump_reference.py wav CHECKPOINT_DIR OUT_DIR [q8_0|q4_k|none] < lines.txt

References: transformers 5.27 (GradiumPhononTTSForConditionalGeneration) for the language model,
and the authors' runtime, ptts 0.10.1 (github.com/gradium-ai/xn-ptts, commit
3b4ddd91ecbe79fe7b85de8564cad4bc15d2f6ad), for text rules, chunks, sampling and whole audio.
Checkpoint: gradium/phonon-31m-en at a924866d9e6e2ad91fc3c797d3ef28587f021026.

Needs torch, transformers, sentencepiece, gguf, safetensors, numpy and ptts.
"""

import io
import json
import random
import shutil
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
import ptts
import torch
from safetensors.torch import load_file, save, save_file

LATENT_FRAMES = 24

# ---------------------------------------------------------------- text

TEXTS = [
    "Hello there.",
    "hi",
    "It costs $5.50 on 3/4/2025.",
    "Dr. Smith lives at 221B Baker St., doesn't he?",
    "The meeting is at 10:30am on Jan 5th, 2024; bring £20, €3.99 or ¥500.",
    "Temperatures of -5°C to 23.5 °F are normal (mostly).",
    "He ran 5km in 25min and 100m in 9.58s!",
    "1,234,567 people, 50% of 3.5M, 1/2 of them & 2/3 more.",
    "Call +1 (555) 123-4567 or mail info@example.com, see https://www.example.com/a/b?c=d.",
    "Version 2.0.1 of GPT-4o; the 21st century, the 1990s, '90s and 1066.",
    "“Smart quotes” – and dashes — and… ellipses.",
    "x² + y³ = z, 5 × 3 ÷ 2 ≥ 7 ± 1, α and Ω.",
    "Rated ★★★★☆ by 10k+ users ❤️ 😀",
    "Louis XIV, Henry VIII, Chapter IV and World War II.",
    "The file is 3.5GB at C:/temp/file.txt and/or 12 MB/s.",
    "ISBN 978-3-16-148410-0, #15, #A12, No. 5, n° 7.",
    "Café naïve résumé, Straße, São Paulo.",
    "$1.2 billion, $3M, US$40, 40 USD, 99¢, 1.5 bn.",
    "From 9-5, Mon-Fri, pages 10–12, 2020-2021, 3-4 days.",
    "NASA, the FBI, U.S.A., Ph.D., e.g. this, i.e. that, etc.",
    "2024-01-05T10:30:00 and 05.01.2024 and 12/25.",
    "0.5, .5, 007, 1e5, 3.14159, -40, 1 000 000.",
    "A 6'2\" man; 5' 10\"; 12\" pizza; 3m² of 10 km².",
    "It's 5 o'clock. 12:00 noon! 23:59? 7 p.m. sharp.",
]

WORDS = (
    "the a model of speech and voice is was runs very small fast on every phone it they we read "
    "text aloud with care Dr. Mr. St. No. vs. etc. e.g. i.e. U.S. NASA FBI AI APIs IBM's it's "
    "don't GPT-4 COVID-19 I II IV XIV King Henry Chapter World War Jan Feb. March April 2nd 1st "
    "21st 103rd Monday Tue at from to in between about 10:30 10:30am 7pm 7 p.m. a.m. 23:59 "
    "12:00:05 1 2 3 5 7 10 11 12 13 20 21 42 99 100 101 110 999 1000 1,000 1,234 12,345,678 "
    "1066 1900 1905 1999 2000 2005 2010 2024 1990s '90s 80s 0.5 .5 3.14 2.50 10.05 -5 -3.2 +4 "
    "1/2 3/4 2/3 5/8 12/25 3/4/2025 12/31/1999 2024-01-05 05.01.2024 $5 $5.50 $0.99 $1 $1.01 "
    "$1,234.56 $3M $2.5bn $1.2 billion £20 £1 €3.99 5€ ¥500 ₹100 US$40 40 USD 99¢ 50% 3.5% "
    "0.1% 100% 5km 10 km 3.5kg 12 lbs 60mph 5'10\" 6ft 12in 250ml 5GB 3.5 MB 12MB/s 100Mbps 2GHz "
    "23°C -5°F 90° 5m² 10km² x² 2³ m/s km/h and/or he/she 24/7 9-5 10-12 10–12 2020-2021 #1 #15 "
    "#A12 #hashtag @user info@example.com www.example.com https://example.com/a/b?c=d&e=f "
    "example.org/path 555-1234 (555) 123-4567 +1-555-123-4567 +44 20 7946 0958 192.168.1.1 v2.0 "
    "2.0.1 10x 3x 10k 10k+ 5M 1.5bn 1e5 007 A4 B2B 3D 4K H2O CO2 mp3 C++ C# R&D AT&T Q&A ... — – "
    "- -- ( ) [ ] ; : , . ! ? \" ' “ ” ‘ ’ … • → = + * ~5 <5 >3 < > ± × ÷ ≥ ≤ ≠ ≈ √ ∞ % & / \\ | ^ "
    "½ ¼ 2½ ❤️ 😀 ★★★☆☆ ★★★½ é naïve café Ω α µm 5µm № n° ª º ² ³ ⁴ ₂ ﬁ １２３ ٣ camelCase "
    "snake_case file.txt a.b end. end! end? (yes) [no] {ok} x=5 a+b 5+5 5*5 *5 5-3 5 - 3 r/w "
    "Rd. Ave. Blvd. Lt. Gen. Prof. Jr. Sr. Inc. Ltd. Co. ft. in. oz. approx. dept. est. min. "
    "max. 5min 25s 3h 2h30 1h 30m 100ms 5hrs"
).split()


def text_cases(count=0, seed=0):
    rng = random.Random(seed)
    texts = list(TEXTS)
    for _ in range(count):
        words = [rng.choice(WORDS) for _ in range(rng.randint(1, 9))]
        texts.append("".join(w + rng.choice([" "] * 12 + ["", ", ", "  ", "\n"]) for w in words))
    return [[t, ptts.normalize(t, lang="en")] for t in texts]


def blob(data):
    return torch.from_numpy(np.frombuffer(bytes(data), dtype=np.uint8).copy())


def blob_json(value):
    return blob(json.dumps(value, ensure_ascii=False).encode())


# ---------------------------------------------------------------- the authors' runtime


def runtime(directory, quant=None):
    return ptts.TTS(model=str(directory), quant=quant, lang="en")


def speak(tts, text, voice=None):
    return torch.from_numpy(np.asarray(tts.synth(text, voice=voice), dtype=np.float32).copy())


# ---------------------------------------------------------------- transformers


def language_model(directory):
    from transformers import GradiumPhononTTSForConditionalGeneration as Model

    model = Model.from_pretrained(directory, dtype=torch.float32, attn_implementation="eager")
    return model.eval()


@torch.no_grad()
def generate(model, tokens, voice, noise, steps):
    """One latent per row of `noise`, each from a whole pass over the sequence, without a cache."""
    cfg = model.config
    prompt = [cfg.audio_prompt_token_id] * voice.shape[0] + list(tokens) + [cfg.audio_bos_token_id]
    latents, hidden, eos = [], [], []
    for n in noise:
        ids = torch.tensor([prompt + [cfg.audio_latent_token_id] * len(latents)])
        audio = torch.stack(latents)[None] if latents else None
        out = model(input_ids=ids, audio_prompt_latents=voice[None], audio_latents=audio)
        h = out.last_hidden_state[:, -1]
        hidden.append(h[0])
        eos.append(out.logits[0, -1])
        latents.append(model.sample_latent(h, n[None], steps)[0])
    return {"latents": torch.stack(latents), "hidden": torch.stack(hidden), "eos": torch.cat(eos)}


# ---------------------------------------------------------------- GGUF


def read_gguf(path):
    """Tensors of a GGUF file in f32, by name, outermost dimension first."""
    import gguf

    out = {}
    for t in gguf.GGUFReader(path).tensors:
        shape = [int(d) for d in reversed(t.shape)]
        data = gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float32)
        out[t.name] = torch.from_numpy(data.copy()).reshape(shape)
    return out


def write_gguf(path, tensors):
    """Q8_0 for the backbone's linear layers and bf16 for the rest, as the released files."""
    import gguf
    from gguf import GGMLQuantizationType as Q

    writer = gguf.GGUFWriter(path, "phonon")
    for name, t in tensors.items():
        quant = ".transformer.layers." in name and t.ndim == 2 and name.startswith("flow_lm.")
        kind = Q.Q8_0 if quant else Q.BF16
        data = gguf.quants.quantize(t.float().numpy(), kind)
        writer.add_tensor(name, data, raw_dtype=kind)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


# ---------------------------------------------------------------- tiny models

CORPUS = [
    "the quick brown fox jumps over the lazy dog. pack my box with five dozen liquor jugs!",
    "Hello there, how are you? I am fine; thank you: it costs five dollars and fifty cents.",
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ 0123456789 'quoted' \"double\" - dash, comma. one two three",
]


def tiny_tokenizer():
    import sentencepiece as spm

    model = io.BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(CORPUS * 20),
        model_writer=model,
        vocab_size=360,
        model_type="unigram",
        character_coverage=1.0,
        unk_id=0,
        bos_id=1,
        eos_id=2,
        pad_id=3,
        control_symbols=["<4>", "<5>", "<6>"],
        normalization_rule_name="identity",
        remove_extra_whitespaces=False,
        byte_fallback=True,
        minloglevel=2,
    )
    return model.getvalue()


def tokenizer_json(tok):
    """The same tokenizer in the form the runtime reads, laid out as the published one."""
    meta = {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": True}
    special = lambda i: tok.is_control(i) or tok.is_unknown(i)
    pieces = [("\0" if special(i) else "") + tok.id_to_piece(i) for i in range(len(tok))]
    flags = dict(single_word=False, lstrip=False, rstrip=False, normalized=False, special=True)
    return json.dumps({
        "version": "1.0", "truncation": None, "padding": None,
        "added_tokens": [dict(id=i, content=p, **flags) for i, p in enumerate(pieces) if special(i)],
        "normalizer": {"type": "Prepend", "prepend": "▁"},
        "pre_tokenizer": meta, "post_processor": None,
        "decoder": {"type": "Sequence",
                    "decoders": [meta, {"type": "ByteFallback"}, {"type": "Fuse"}]},
        "model": {"type": "Unigram", "unk_id": 0, "byte_fallback": True,
                  "vocab": [[p, tok.get_score(i)] for i, p in enumerate(pieces)]},
    })


def tiny_config(vocab, name):
    """The published layout of `name`, small."""
    flow = dict(
        d_model=32, num_heads=4, num_layers=2, dim_feedforward=64, max_period=10000.0,
        n_bins=vocab, lut_dim=32, flow_dim=16, flow_depth=2, ldim=8,
    )
    mimi = dict(
        channels=1, sample_rate=1200, frame_rate=12.5, dimension=24, quantizer_dimension=8,
        quantizer_output_dimension=24, n_filters=4, n_residual_layers=1, ratios=[4, 3, 2],
        kernel_size=7, last_kernel_size=3, residual_kernel_size=3, dilation_base=2, compress=2,
        transformer_d_model=24, transformer_num_heads=4, transformer_num_layers=2,
        transformer_layer_scale=0.01, transformer_context=10, transformer_max_period=10000.0,
        transformer_dim_feedforward=48,
    )
    speaker = {"prefix": "mimi_speaker", "mimi": dict(mimi, dimension=16, transformer_d_model=16,
                                                       quantizer_output_dimension=16)}
    lut = dict(n_bins=7, dim=16, tokenizer="noop", possible_values=["0", "1", "2"])
    delta = dict(scale_factor=1000.0, dim=8, max_period=10000.0)
    cfg = dict(
        languages=["en"], embeddings_ext=["cafe@1"], flow_lm=flow, mimi=mimi, temp=0.8,
        lsd_decode_steps=1, eos_threshold=4.0, model_id=dict(sig="0", epoch=1),
        weights_name="model.safetensors", tokenizer_name="tokenizer.model", speaker_mimi=speaker,
        conditioners=[
            dict(type="lut", lut=lut, name="num_speakers"),
            dict(type="continuous", continuous=delta, name="duration_delta"),
        ],
        fuser=dict(sum=["num_speakers", "duration_delta"],
                   prepend=["transcript_in_segment", "speaker_wavs"]),
        audio_prompt_min_duration=2.5,
    )
    if name == "phonon":
        flow.update(time_rms_norm="rms", gelu="erf")
        mimi.update(gelu="erf")
        cfg["lsd_decode_steps"] = 2
    elif name == "grouped":  # every optional width, and two residual blocks per stage
        flow.update(time_rms_norm="rms", gelu="erf", z_dim=24, attn_dim=48, num_kv_heads=2)
        mimi.update(gelu="tanh", decoder_dimension=20, n_residual_layers=2)
    elif name == "drifting":
        flow.update(time_rms_norm="rms", gelu="erf", flow_type="drifting")
    elif name == "pocket":  # the older defaults, no conditions
        flow.update(flow_type="pointwise")
        del cfg["model_id"], cfg["conditioners"], cfg["fuser"]
    return cfg


def tiny_weights(cfg, seed):
    g = torch.Generator().manual_seed(seed)
    out = {}

    def rand(name, *shape, scale=None):
        fan = shape[1] * (shape[2] if len(shape) == 3 else 1) if len(shape) > 1 else 0
        scale = scale or (fan**-0.5 if fan else 0.1)
        out[name] = torch.randn(*shape, generator=g) * scale

    def norm(name, d):
        out[name + ".weight"] = 1 + 0.1 * torch.randn(d, generator=g)
        rand(name + ".bias", d)

    def linear(name, o, i, scale=None):
        rand(name + ".weight", o, i, scale=scale)
        rand(name + ".bias", o)

    f, m = cfg["flow_lm"], cfg["mimi"]
    d, ldim, fd = f["d_model"], f["ldim"], f["flow_dim"]
    attn = f.get("attn_dim", d)
    kv = attn // f["num_heads"] * f.get("num_kv_heads", f["num_heads"])
    cond = f.get("z_dim", d)
    pre = "flow_lm.condition_provider.conditioners."
    rand(pre + "transcript_in_segment.embed.weight", f["n_bins"] + 1, d, scale=0.5)
    rand(pre + "transcript_in_segment.learnt_padding", 1, 1, d)
    rand(pre + "speaker_wavs.output_proj.weight", d, cfg["speaker_mimi"]["mimi"]["dimension"])
    for c in cfg.get("conditioners", []):
        dim = c[c["type"]]["dim"]
        if c["type"] == "lut":
            rand(pre + c["name"] + ".embed.weight", c["lut"]["n_bins"] + 1, dim, scale=0.5)
        rand(pre + c["name"] + ".output_proj.weight", d, dim)
        rand(pre + c["name"] + ".learnt_padding", 1, 1, d)
    rand("flow_lm.bos_emb", ldim, scale=1.0)
    rand("flow_lm.emb_mean", ldim)
    out["flow_lm.emb_std"] = 1 + 0.2 * torch.rand(ldim, generator=g)
    rand("flow_lm.input_linear.weight", d, ldim)
    for i in range(f["num_layers"]):
        p = f"flow_lm.transformer.layers.{i}."
        norm(p + "norm1", d)
        norm(p + "norm2", d)
        rand(p + "self_attn.in_proj.weight", attn + 2 * kv, d)
        rand(p + "self_attn.out_proj.weight", d, attn)
        rand(p + "linear1.weight", f["dim_feedforward"], d)
        rand(p + "linear2.weight", d, f["dim_feedforward"])
    norm("flow_lm.out_norm", d)
    if "z_dim" in f:
        rand("flow_lm.z_proj.weight", cond, d)
    linear("flow_lm.out_eos", 1, cond)
    n = "flow_lm.flow_net."
    linear(n + "input_proj", fd, ldim)
    linear(n + "cond_embed", fd, cond)
    if f.get("flow_type", "lsd") == "lsd":
        for i in range(2):
            t = f"{n}time_embed.{i}."
            out[t + "freqs"] = torch.exp(-np.log(10000.0) * torch.arange(128) / 128).float()
            linear(t + "mlp.0", fd, 256)
            linear(t + "mlp.2", fd, fd)
            out[t + "mlp.3.alpha"] = 1 + 0.1 * torch.randn(fd, generator=g)
        for i, (o, k) in enumerate([(32, 2), (32, 32), (32, 32), (1, 32)]):
            linear(f"flow_lm.flow.w_s_t.{3 * i}", o, k)
    for i in range(f["flow_depth"]):
        b = f"{n}res_blocks.{i}."
        norm(b + "in_ln", fd)
        linear(b + "mlp.0", fd, fd)
        linear(b + "mlp.2", fd, fd)
        linear(b + "adaLN_modulation.1", 3 * fd, fd)
    linear(n + "final_layer.adaLN_modulation.1", 2 * fd, fd)
    linear(n + "final_layer.linear", ldim, fd)

    dim, td = m["dimension"], m["transformer_d_model"]
    steps = int(m["sample_rate"] / np.prod(m["ratios"]) / m["frame_rate"])
    rand("mimi.quantizer.output_proj.weight", dim, ldim, 1)
    rand("mimi.upsample.convtr.convtr.weight", dim, 1, 2 * steps, scale=0.5)
    for i in range(m["transformer_num_layers"]):
        p = f"mimi.decoder_transformer.transformer.layers.{i}."
        norm(p + "norm1", td)
        norm(p + "norm2", td)
        rand(p + "self_attn.in_proj.weight", 3 * td, td)
        rand(p + "self_attn.out_proj.weight", td, td)
        rand(p + "linear1.weight", m["transformer_dim_feedforward"], td)
        rand(p + "linear2.weight", td, m["transformer_dim_feedforward"])
        rand(p + "layer_scale_1.scale", td, scale=0.5)
        rand(p + "layer_scale_2.scale", td, scale=0.5)
    wide = m.get("decoder_dimension", dim)
    if wide != td:
        rand("mimi.decoder_transformer.output_proj.0.weight", wide, td)
    c = m["n_filters"] * 2 ** len(m["ratios"])
    s = "mimi.decoder.model."

    def conv(name, o, i, k):
        rand(name + ".weight", o, i, k)
        rand(name + ".bias", o)

    conv(s + "0.conv", c, wide, m["kernel_size"])
    at = 1
    for r in m["ratios"]:
        rand(f"{s}{at + 1}.convtr.weight", c, c // 2, 2 * r, scale=(c / 2) ** -0.5)
        rand(f"{s}{at + 1}.convtr.bias", c // 2)
        c //= 2
        at += 2
        for _ in range(m["n_residual_layers"]):
            conv(f"{s}{at}.block.1.conv", c // m["compress"], c, m["residual_kernel_size"])
            conv(f"{s}{at}.block.3.conv", c, c // m["compress"], 1)
            at += 1
    conv(f"{s}{at + 1}.conv", 1, c, m["last_kernel_size"])
    out[f"{s}{at + 1}.conv.weight"] *= 0.1
    return {k: v.to(torch.bfloat16).contiguous() for k, v in out.items()}


def transformers_config(cfg):
    """The transformers fields of a runtime config, as the published config.json has them."""
    f = cfg["flow_lm"]
    luts = {c["name"]: c[c["type"]] for c in cfg["conditioners"]}
    return dict(
        architectures=["GradiumPhononTTSForConditionalGeneration"], model_type="gradium_phonon_tts",
        vocab_size=f["n_bins"] + 1, hidden_size=f["d_model"], num_hidden_layers=f["num_layers"],
        num_attention_heads=f["num_heads"], intermediate_size=f["dim_feedforward"],
        latent_dim=f["ldim"], audio_prompt_dim=cfg["speaker_mimi"]["mimi"]["dimension"],
        num_speakers_vocab_size=luts["num_speakers"]["n_bins"] + 1,
        num_speakers_embedding_dim=luts["num_speakers"]["dim"],
        duration_delta_embedding_dim=luts["duration_delta"]["dim"],
        flow_head_config=dict(
            hidden_size=f["flow_dim"], num_hidden_layers=f["flow_depth"], latent_dim=f["ldim"],
            condition_dim=f["d_model"], frequency_embedding_size=256,
            flow_type=f.get("flow_type", "lsd"),
        ),
    )


TINY_TEXTS = [
    "Hello there.",
    "the fox jumps over the dog! how are you? I am fine. one two three",
    "one two three four, " * 12 + "five; " + "six seven eight nine ten " * 6 + "end",
    "x" * 230,
]


# Seeds whose models speak for a while and do not amplify rounding from frame to frame.
TINY_SEEDS = {"phonon": 110, "grouped": 1, "drifting": 72, "pocket": 13}


def tiny(out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = tiny_tokenizer()
    import sentencepiece as spm

    tok = spm.SentencePieceProcessor(model_proto=tokenizer)
    for name, seed in TINY_SEEDS.items():
        cfg = tiny_config(tok.get_piece_size(), name)
        weights = tiny_weights(cfg, seed)
        g = torch.Generator().manual_seed(100 + seed)
        d, wide = cfg["flow_lm"]["d_model"], cfg["speaker_mimi"]["mimi"]["dimension"]
        # One voice as speaker latents, channels first, and one as ready rows.
        latents = torch.randn(1, wide, 37, generator=g)
        default = save({"speaker_wavs": latents}, {"sig": "cafe", "epoch": "1"})
        ready = save({"emb": torch.randn(1, 9, d, generator=g)}, {"model_ext": "cafe@1"})
        out = {}
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "voices").mkdir()
            (tmp / "tokenizer.json").write_text(tokenizer_json(tok))
            (tmp / "default-voice.safetensors").write_bytes(default)
            (tmp / "voices/ready.safetensors").write_bytes(ready)
            save_file(weights, tmp / "model.safetensors")
            if name in ("phonon", "drifting"):
                (tmp / "config.json").write_text(json.dumps(cfg | transformers_config(cfg)))
                noise = torch.randn(LATENT_FRAMES, 8, generator=g) * 0.3**0.5
                tokens = tok.encode("Hello there, how are you? five dozen jugs of liquor over it.")
                steps, voice = cfg["lsd_decode_steps"], latents[0].T
                run = lambda d: generate(language_model(d), tokens, voice, noise, steps)
                res = run(tmp)
                out |= {"noise": noise, "tokens": torch.tensor(tokens, dtype=torch.int32)}
                out |= {f"float.{k}": v for k, v in res.items()}
                # An end of speech after some frames, not at the first.
                eos = res["eos"]
                cfg["eos_threshold"] = round((eos[:6].max() + eos[6:].max()).item() / 2, 4)
                if name == "phonon":
                    write_gguf(tmp / "model.q8.gguf", weights)
                    out["model.q8.gguf"] = blob((tmp / "model.q8.gguf").read_bytes())
                    q8 = tmp / "q8"
                    q8.mkdir()
                    shutil.copy(tmp / "config.json", q8)
                    save_file(read_gguf(tmp / "model.q8.gguf"), q8 / "model.safetensors")
                    out |= {f"q8.{k}": v for k, v in run(q8).items()}
                    (tmp / "model.q8.gguf").unlink()
            (tmp / "config.json").write_text(json.dumps(cfg))
            tts = runtime(tmp)
            texts = TINY_TEXTS if name == "phonon" else ["Hello there.", "the fox! how are you?"]
            for i, text in enumerate(texts):
                voice = "ready" if i == 1 else None
                out[f"audio.{i}"] = speak(tts, text, voice)
            out["model.safetensors"] = blob((tmp / "model.safetensors").read_bytes())
        out |= {
            "config.json": blob_json(cfg),
            "tokenizer.model": blob(tokenizer),
            "default-voice.safetensors": blob(default),
            "voices/ready.safetensors": blob(ready),
            "texts": blob_json(texts),
        }
        save_file({k: v.contiguous() for k, v in out.items()}, out_dir / f"{name}.safetensors")
        print(name, {k: tuple(v.shape) for k, v in out.items() if v.dtype == torch.float32})
    save_file({"cases": blob_json(text_cases(400))}, out_dir / "text.safetensors")


# ---------------------------------------------------------------- the published model

REAL_TEXTS = [
    "Hello there, this is a short test of the Phonon model. It costs $5.50 on 3/4/2025.",
    "Thanks!",
    "The museum opens at 9:30 a.m. and closes at 5 p.m. Tickets are £12 for adults and £6.50 for "
    "children under 16. On Dec 24th it closes early, so please plan ahead! Is there parking? Yes, "
    "about 200 m from the entrance.",
]


def real(checkpoint, out_file):
    import sentencepiece as spm

    tok = spm.SentencePieceProcessor(model_file=str(checkpoint / "tokenizer.model"))
    voice = load_file(checkpoint / "default-voice.safetensors")
    voice = voice["speaker_wavs"].reshape(voice["speaker_wavs"].shape[-2:]).T
    tokens = tok.encode("Hello there, this is a short test of the Phonon model.")
    noise = torch.randn(LATENT_FRAMES, 32, generator=torch.Generator().manual_seed(0)) * 0.3**0.5
    out = {"tokens": torch.tensor(tokens, dtype=torch.int32), "noise": noise}
    for kind, file in [("float", None), ("q8", "model.q8.gguf"), ("q4k", "model.q4k.gguf")]:
        with tempfile.TemporaryDirectory() as tmp:
            where = checkpoint
            if file:
                where = Path(tmp)
                shutil.copy(checkpoint / "config.json", where)
                save_file(read_gguf(checkpoint / file), where / "model.safetensors")
            res = generate(language_model(where), tokens, voice, noise, 1)
        out |= {f"{kind}.{k}": v for k, v in res.items()}
        print(kind, "eos", res["eos"].tolist()[:3])
    tts = runtime(checkpoint)
    for i, text in enumerate(REAL_TEXTS):
        out[f"audio.{i}"] = speak(tts, text)
        print("audio", i, out[f"audio.{i}"].shape)
    out["texts"] = blob_json(REAL_TEXTS)
    out["cases"] = blob_json(text_cases(20000, seed=1))
    save_file({k: v.contiguous() for k, v in out.items()}, out_file)


def wav(checkpoint, out_dir, quant):
    tts = runtime(checkpoint, None if quant == "none" else quant)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, line in enumerate(sys.stdin.read().splitlines()):
        with wave.open(str(out_dir / f"{i:02}.wav"), "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(tts.sample_rate)
            pcm = np.clip(speak(tts, line).numpy(), -1, 1) * 32767
            f.writeframes(pcm.round().astype(np.int16).tobytes())


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    if command == "tiny":
        tiny(Path(args[0]))
    elif command == "real":
        real(Path(args[0]), args[1])
    elif command == "text":
        save_file({"cases": blob_json(text_cases(20000, seed=2))}, args[0])
    elif command == "wav":
        wav(Path(args[0]), Path(args[1]), args[2] if len(args) > 2 else "q8_0")
    else:
        sys.exit(__doc__)
