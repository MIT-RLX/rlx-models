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


"""Reference values for rlx-caramel.

    python scripts/caramel_dump_reference.py tiny CARAMEL_PY crates/rlx-caramel/tests/fixtures
    python scripts/caramel_dump_reference.py text CHECKPOINT_DIR text.safetensors
    python scripts/caramel_dump_reference.py real CHECKPOINT_DIR reference.safetensors
    python scripts/caramel_dump_reference.py wav CHECKPOINT_DIR OUT_DIR stream|take|best [bf16|f32] < lines.txt

Reference: the authors' caramel.py (huggingface.co/naklecha/caramel-2, revision
c9d3330b16626cbbf49339387c67386326aed792), run with mlx 0.32.5 on the CPU. The code asks for bf16
arithmetic; "f32" replaces the type in its source and leaves only the noise in bf16, so that both
sides start from the same noise. Lines for "wav" are "text", "voice|text" or "voice|tone|text".

Needs mlx[cpu]==0.32.5 and the packages of the checkpoint's requirements.txt.
"""

import json
import random
import sys
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

mx.disable_compile()  # its CPU backend wants a C++ compiler at run time
F32 = mx.float32

TEXTS = [
    ("caramel-2-female", "normal", "Hey, have you got a minute? I was, um, just calling to check in."),
    ("caramel-2-male", "happy", "Wait, hold on... <p:500> you actually got the apartment?"),
    ("caramel-2-female", "serious", "Yes."),
]


def load(path: Path, f32: bool):
    """caramel.py as a module, in f32 when asked."""
    src = path.read_text()
    if f32:
        draw = "self.feat_dim), dtype=mx.bfloat16)"
        assert src.count(draw) == 3  # two draws of noise and the first condition, which is zero
        src = src.replace("mx.random.normal((cap, 1, self.patch_size, self.feat_dim), dtype=mx.bfloat16)",
                          "mx.random.normal((cap, 1, self.patch_size, self.feat_dim), dtype=NOISE).astype(mx.float32)")
        assert src.count("dtype=NOISE") == 2
        src = src.replace("mx.bfloat16", "mx.float32")
    ns = {"__name__": "caramel", "__file__": str(path.resolve()), "NOISE": mx.bfloat16}
    exec(compile(src, str(path), "exec"), ns)
    return ns


def blas_linear(ns):
    """mlx's CPU matmul runs at under 1 GFLOP/s here. For the published model, hand the linear
    layers to numpy's OpenBLAS: f32 inside, and the result rounded to the layer's type. Their
    weights go to a temporary file (4.4 GB) that is mapped, not held in memory."""
    nn, engine = ns["nn"], ns["CaramelAcousticModel"]
    load_weights = engine.load_weights

    def spill(self, *a, **k):
        load_weights(self, *a, **k)
        with tempfile.TemporaryFile() as f:
            layers = [m for _, m in self.named_modules() if isinstance(m, nn.Linear)]
            for m in layers:
                at, shape = f.tell(), m.weight.shape
                npy(m.weight).tofile(f)
                dict.__setitem__(m, "weight", mx.zeros((1,)))
                m.__dict__["_np"] = (at, shape)
                mx.clear_cache()
            f.flush()
            for m in layers:
                at, shape = m.__dict__["_np"]
                m.__dict__["_np"] = np.memmap(f, np.float32, "r", at, shape).T

    def call(self, x):
        y = npy(x).reshape(-1, x.shape[-1]) @ self.__dict__["_np"]
        if "bias" in self:
            y += npy(self.bias)
        return mx.array(y.reshape(*x.shape[:-1], -1)).astype(x.dtype)

    engine.load_weights = spill
    nn.Linear.__call__ = call


def npy(x):
    return np.array(x.astype(F32) if x.dtype == mx.bfloat16 else x)


def save(path, tensors, meta=None):
    tensors = {k: mx.array(np.ascontiguousarray(v)) for k, v in tensors.items()}
    mx.save_safetensors(str(path), tensors, metadata=meta or {})
    print(path, Path(path).stat().st_size, "bytes")


# ---------------------------------------------------------------- tiny models

# Draws of the stop head for which the four takes differ in length and one is cut off.
STOP_SEEDS = {"a": 1, "b": 10}


def tiny_config(variant):
    b = variant == "b"
    hd = 8 if b else 16
    rng = np.random.default_rng(3)
    ropes = [np.round(np.sort(rng.uniform(1, 9, hd // 2)), 4).tolist() for _ in range(2)]
    return {
        "model": "caramel-2", "sample_rate": 48000, "patch_size": 3 if b else 4, "feat_dim": 6,
        "max_length": 512, "fsq_dim": 12, "fsq_scale": 9,
        "backbone": {
            "vocab_size": 430, "hidden_size": 32, "intermediate_size": 48, "num_layers": 2,
            "num_heads": 4, "num_kv_heads": 1 if b else 2, "head_dim": hd, "rms_eps": 1e-5,
            "rope_theta": 10000, "max_pos": 2048 if b else 1024, "rope_orig_max_pos": 1024,
            "rope_short_factor": ropes[0], "rope_long_factor": ropes[1],
            "residual_layers": 1, "residual_no_rope": not b,
        },
        "encoder": {"hidden_size": 16, "intermediate_size": 24, "num_layers": 1, "num_heads": 2, "head_dim": hd},
        "flow": {"hidden_size": 24, "intermediate_size": 40, "num_layers": 2, "num_heads": 2, "head_dim": hd},
        "vocoder_rates": [5, 2] if b else [2, 3],
    }


def tiny_files(cfg, out: Path, seed):
    rng = np.random.default_rng(seed)
    b, e, f = cfg["backbone"], cfg["encoder"], cfg["flow"]
    w = {}

    def lin(name, o, i, bias=True, gain=1.0):
        w[name + ".weight"] = rng.normal(0, gain / np.sqrt(i), (o, i))
        if bias:
            w[name + ".bias"] = rng.normal(0, 0.1, o)

    def stack(pre, h, inter, layers, heads, hd):
        for l in range(layers):
            p = f"{pre}.layers.{l}"
            lin(p + ".self_attn.q_proj", heads * hd, h, False)
            lin(p + ".self_attn.k_proj", b["num_kv_heads"] * hd, h, False)
            lin(p + ".self_attn.v_proj", b["num_kv_heads"] * hd, h, False)
            lin(p + ".self_attn.o_proj", h, heads * hd, False)
            lin(p + ".mlp.gate_proj", inter, h, False)
            lin(p + ".mlp.up_proj", inter, h, False)
            lin(p + ".mlp.down_proj", h, inter, False)
            w[p + ".input_layernorm.weight"] = rng.uniform(0.5, 1.5, h)
            w[p + ".post_attention_layernorm.weight"] = rng.uniform(0.5, 1.5, h)
        w[pre + ".norm.weight"] = rng.uniform(0.5, 1.5, h)

    d, eh, fh, feat = b["hidden_size"], e["hidden_size"], f["hidden_size"], cfg["feat_dim"]
    w["base_lm.embed_tokens.weight"] = np.concatenate([
        rng.normal(0, 1, (120, d)), np.random.default_rng(1).normal(0, 1, (b["vocab_size"] - 120, d))])
    stack("base_lm", d, b["intermediate_size"], b["num_layers"], b["num_heads"], b["head_dim"])
    stack("residual_lm", d, b["intermediate_size"], b["residual_layers"], b["num_heads"], b["head_dim"])
    w["feat_encoder.special_token"] = rng.normal(0, 1, (1, 1, 1, eh))
    lin("feat_encoder.in_proj", eh, feat)
    stack("feat_encoder.encoder", eh, e["intermediate_size"], e["num_layers"], e["num_heads"], e["head_dim"])
    est = "feat_decoder.estimator"
    lin(est + ".in_proj", fh, feat)
    lin(est + ".cond_proj", fh, feat)
    lin(est + ".out_proj", feat, fh)
    for t in ("time_mlp", "delta_time_mlp"):
        lin(f"{est}.{t}.linear_1", fh, fh)
        lin(f"{est}.{t}.linear_2", fh, fh)
    stack(est + ".decoder", fh, f["intermediate_size"], f["num_layers"], f["num_heads"], f["head_dim"])
    lin("fsq_layer.in_proj", cfg["fsq_dim"], d)
    lin("fsq_layer.out_proj", d, cfg["fsq_dim"])
    lin("enc_to_lm_proj", d, eh)
    lin("lm_to_dit_proj", fh, d)
    lin("res_to_dit_proj", fh, d)
    lin("fusion_concat_proj", d, 2 * d)
    lin("stop_proj", d, d)
    lin("stop_head", 2, d, False)
    # So that takes stop at different lengths, and some do not stop.
    stop = np.random.default_rng(STOP_SEEDS[chr(seed)]).normal(0, 0.1, d)
    w["stop_head.weight"][1] = w["stop_head.weight"][0] + stop
    mx.save_safetensors(str(out / "model.safetensors"),
                        {k: mx.array(v.astype(np.float32)).astype(mx.bfloat16) for k, v in w.items()})

    v = {}
    ch = 16

    def cw(*s):
        return rng.normal(0, 1 / np.sqrt(s[1] * s[2]), s)

    v["in0.w"], v["in0.b"] = cw(feat, 7, 1), rng.normal(0, 0.05, feat)
    v["in1.w"], v["in1.b"] = cw(ch, 1, feat), rng.normal(0, 0.05, ch)
    for i, r in enumerate(cfg["vocoder_rates"]):
        p, o = f"b{i}", ch // 2
        v[p + ".sr_scale"], v[p + ".sr_bias"] = rng.uniform(0.5, 1.5, (1, 1, ch)), rng.normal(0, 0.1, (1, 1, ch))
        v[p + ".up_a"] = rng.uniform(0.3, 2, (1, 1, ch))
        v[p + ".up_w"], v[p + ".up_b"] = cw(o, 2 * r, ch) * np.sqrt(r), rng.normal(0, 0.05, o)
        for j in range(3):
            q = f"{p}.r{j}"
            v[q + ".a0"], v[q + ".a2"] = rng.uniform(0.3, 2, (1, 1, o)), rng.uniform(0.3, 2, (1, 1, o))
            v[q + ".w1"], v[q + ".b1"] = cw(o, 7, 1), rng.normal(0, 0.05, o)
            v[q + ".w3"], v[q + ".b3"] = cw(o, 1, o), rng.normal(0, 0.05, o)
        ch = o
    v["out.a"] = rng.uniform(0.3, 2, (1, 1, ch))
    v["out.w"], v["out.b"] = cw(1, 7, ch), rng.normal(0, 0.05, 1)
    save(out / "vocoder.safetensors", {k: x.astype(np.float32) for k, x in v.items()})

    voices = {}
    for name, n in (("caramel-2-female", 5), ("caramel-2-male", 3)):
        for k, layers in (("bk", b["num_layers"]), ("bv", b["num_layers"]),
                          ("rk", b["residual_layers"]), ("rv", b["residual_layers"])):
            x = rng.normal(0, 1, (layers, 1, b["num_kv_heads"], n, b["head_dim"])).astype(np.float32)
            voices[f"{name}.{k}"] = mx.array(x).astype(mx.bfloat16)
        voices[f"{name}.vec"] = mx.array(rng.normal(0, 1, feat).astype(np.float32))
    mx.save_safetensors(str(out / "voices.safetensors"), voices)
    (out / "config.json").write_text(json.dumps(cfg))


LOW = chr(0x2581)  # the tokenizer's space
TOKENIZER_TEXTS = [
    "Hello there.", "  spaced   out" + chr(9) + "tabs" + chr(10) + "and lines ", "I... I think so, um.",
    "Wait<p:200>what?", "<p:900>", "<p:500> a <p:200><p:200> b", "p:200> <p:300>",
    "naïve café 😀 你好", "A<s>b</s>c<unk>", "<|im_end|> x", LOW * 2 + " low line",
    chr(0x1C) + " a" + chr(0x85) + "b" + chr(0xA0) + "c", "İstanbul ẞ " + chr(0xFB01) + "n", "zzzzqqqq" * 9,
]


def tiny_tokenizer(out: Path):
    from tokenizers import Tokenizer, models, normalizers, trainers
    corpus = ["the voice model says hello there and I think so um what a wait low line spaced out tabs",
              "hello hello there there think think", "I... I think so, um. what? wait!"] * 4
    tok = Tokenizer(models.BPE(unk_token="<unk>", fuse_unk=True, byte_fallback=True))
    tok.normalizer = normalizers.Sequence([normalizers.Prepend(LOW), normalizers.Replace(" ", LOW)])
    special = ["<unk>", "<s>", "</s>"]
    tok.train_from_iterator(corpus, trainers.BpeTrainer(
        vocab_size=430, special_tokens=special + [f"<0x{i:02X}>" for i in range(256)], show_progress=False))
    d = json.loads(tok.to_str())
    # The bytes are plain vocabulary, as in the published file, not added tokens.
    d["added_tokens"] = [t for t in d["added_tokens"] if t["content"] in special]
    (out / "tokenizer.json").write_text(json.dumps(d, ensure_ascii=False))


def pseudo_speech(rng, seconds, rate=48000):
    """A buzz with pitch, syllables and breath noise, for the scoring and mastering."""
    t = np.arange(int(seconds * rate)) / rate
    f0 = 140 + 30 * np.sin(2 * np.pi * 0.7 * t + rng.uniform(0, 6))
    phase = 2 * np.pi * np.cumsum(f0) / rate
    x = sum(np.sin(k * phase) / k for k in range(1, 12))
    env = np.clip(np.sin(2 * np.pi * 1.7 * t + rng.uniform(0, 6)) + 0.4, 0, 1)
    return (0.12 * rng.uniform(0.5, 1.5) * env * x + 0.002 * rng.normal(size=t.size)).astype(np.float32)


def pcm16(x):
    return np.round(np.clip(x, -1, 1) * 32767).astype(np.int16)


def sound_cases(ns):
    rng = np.random.default_rng(11)
    out = {}
    # Short and at a few levels, one with a click for the limiter; 16-bit so that the file stays small.
    for i, (sec, gain) in enumerate([(0.7, 1.0), (0.3, 0.2), (0.2, 0.0001), (0.8, 3.0)]):
        x = pseudo_speech(rng, sec) * gain
        if i == 3:
            x[20000:20040] = 0.9
        x = pcm16(x)
        y = ns["_master_audio"](x.astype(np.float32) / 32768)
        out[f"master.{i}.in"] = x
        # Every seventh sample says as much as all of them.
        out[f"master.{i}.out"] = y[::7].astype(np.float32)
    ref = rng.normal(size=6).astype(np.float32)
    out["score.vec"] = ref
    best = []
    for case in range(3):
        cands = []
        for k in range(4):
            x = pcm16(pseudo_speech(rng, 0.25 + 0.05 * rng.integers(0, 4)) * rng.uniform(0.3, 1.5))
            if case == 0:
                x = x[:48 * 100]  # all too short to judge
            p = (ref + rng.normal(0, 1, (12, 6))).astype(np.float32)
            stop = bool(rng.integers(0, 4))
            out[f"score.{case}.{k}.wav"], out[f"score.{case}.{k}.patches"] = x, p
            out[f"score.{case}.{k}.stop"] = np.array([stop], np.int32)
            cands.append((p, x.astype(np.float32) / 32768, stop))
        best.append(ns["_score_candidates"](cands, ref))
    print("picked", best)
    out["score.best"] = np.array(best, np.int32)
    return out


def tiny(caramel: Path, fixtures: Path):
    ns = load(caramel, True)
    ns["shutil"].which = lambda _: None  # no Opus pass
    for variant in "ab":
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cfg = tiny_config(variant)
            tiny_files(cfg, tmp, ord(variant))
            tiny_tokenizer(tmp)
            eng = ns["CaramelEngine"](tmp)
            out = {}
            for f in ("model", "vocoder", "voices"):
                for k, v in mx.load(str(tmp / f"{f}.safetensors")).items():
                    out[f"{f}/{k}"] = v
            meta = {"tokenizer": (tmp / "tokenizer.json").read_text(), "config": json.dumps(cfg)}
            if variant == "a":
                tok = ns["CaramelTokenizer"](tmp / "tokenizer.json")
                cases = [[t, tok.encode(t)] for t in TOKENIZER_TEXTS]
            ids = [1, 7, 40, 99, 3, 77, 12]
            eng.tokenizer.encode = lambda _: list(ids)
            out["ids"] = mx.array(np.array(ids, np.int32))
            for voice in ns["VOICES"]:
                out[f"stream.{voice}"] = mx.array(np.concatenate(list(eng.stream("x", voice))))
                seq = list(eng._patches("x", voice, 5, 4, "normal", "linear120_185"))
                out[f"one.{voice}"] = mx.concatenate(seq, axis=1)[0]
                takes = eng._patches_batch("x", voice, 9, 3, "normal", "flat125", 4)
                for k, (p, stopped) in enumerate(takes):
                    out[f"batch.{voice}.{k}"] = p[0]
                    out[f"batch.{voice}.{k}.stop"] = mx.array([int(stopped)])
                print(variant, voice, len(seq), [(p.shape[1] // cfg["patch_size"], s) for p, s in takes])
            path = fixtures / f"tiny_{variant}.safetensors"
            mx.save_safetensors(str(path), out, metadata=meta)
            print(path, path.stat().st_size, "bytes")
    out = sound_cases(ns)
    for seed, n in ((0, 7), (697, 1024), (2**40 + 3, 9)):
        mx.random.seed(seed)
        for draw in range(2):
            out[f"noise.{seed}.{n}.{draw}"] = npy(mx.random.normal((n,), dtype=mx.bfloat16))
    save(fixtures / "sound.safetensors", out, {"tokens": json.dumps(cases)})


# ---------------------------------------------------------------- the published model

def random_texts(n):
    rng = random.Random(5)
    words = ("the a I you um, uh... don't it's Caramel voice phone 12 3.5 $40 Dr. e-mail NASA re-do — “quoted” "
             "café 你好 😀 <p:200> <p:500> <s> <unk> </s> <|im_end|> ▁x ?! (aside) foo_bar http://a.b/c?d=e").split(" ")
    codes = [*range(32, 127), 9, 10, 0x1C, 0x85, 0xA0, 0xE9, 0x130, 0x2581, 0x3042, 0x1F600, 0x5D0]
    out = []
    while len(out) < n:
        if rng.random() < 0.5:
            t = rng.choice([" ", "  ", ""]).join(rng.choice(words) for _ in range(rng.randint(1, 25)))
        else:
            t = "".join(chr(rng.choice(codes)) for _ in range(rng.randint(1, 60)))
        if t.strip():
            out.append(t)
    return out


def text(ckpt: Path, out):
    ns = load(ckpt / "caramel.py", True)
    tok = ns["CaramelTokenizer"](ckpt / "tokenizer.json")
    cases = [[t, tok.encode(t)] for t in TOKENIZER_TEXTS + [t for _, _, t in TEXTS] + random_texts(5000)]
    save(out, {"none": np.zeros(1, np.float32)}, {"tokens": json.dumps(cases)})


def real(ckpt: Path, out):
    ns = load(ckpt / "caramel.py", True)
    blas_linear(ns)
    eng = ns["CaramelEngine"](ckpt)
    engine, m = ns["CaramelEngine"], eng.model
    silu = ns["nn"].silu
    prefix, ar_step = engine._prepare_prefix, engine._get_ar_step
    mus, stops, last = [], [], {}

    def prepare(self, *a):
        r = prefix(self, *a)
        last["res"] = r[1]
        return r

    def recorded(self, cache_len, batch=1):
        f = ar_step(self, cache_len, batch)

        def run(lm_h, pred, pos, *caches):
            mus.append(npy(mx.concatenate([m.lm_to_dit_proj(lm_h), m.res_to_dit_proj(last["res"])], axis=-1)))
            stops.append(npy(m.stop_head(silu(m.stop_proj(lm_h)))))
            o = f(lm_h, pred, pos, *caches)
            last["res"] = o[2]
            return o
        return run

    engine._prepare_prefix, engine._get_ar_step = prepare, recorded
    t, meta = {}, []
    for i, (voice, style, line) in enumerate(TEXTS):
        mus.clear()
        stops.clear()
        start = time.perf_counter()
        patches = [npy(p)[0] for p in eng._patches(line, voice, 697, 7, style, "cosine125_180")]
        took = time.perf_counter() - start
        t[f"{i}.patches"], t[f"{i}.mu"], t[f"{i}.stop"] = np.stack(patches), np.concatenate(mus), np.concatenate(stops)
        state, wav = {}, []
        for k in range(0, len(patches), 2):
            wav.append(eng.vocoder.decode(mx.array(np.concatenate(patches[k:k + 2]))[None], state))
        t[f"{i}.wav"] = np.concatenate(wav)
        meta.append([voice, style, line])
        print(voice, style, len(patches), f"{took:.1f} s for {len(t[f'{i}.wav']) / 48000:.2f} s of audio", flush=True)
    # One 16-step take of the first text: what "generate" makes four of.
    voice, style, line = TEXTS[0]
    t["steps16"] = np.stack([npy(p)[0] for p in eng._patches(line, voice, 697, 16, style, "cosine125_180")])
    save(out, t, {"texts": json.dumps(meta)})


def wav(ckpt: Path, out: Path, mode, dtype):
    import soundfile as sf
    ns = load(ckpt / "caramel.py", dtype == "f32")
    ns["shutil"].which = lambda _: None  # no Opus pass
    blas_linear(ns)
    eng = ns["CaramelEngine"](ckpt)
    out.mkdir(parents=True, exist_ok=True)
    for i, line in enumerate(sys.stdin.read().splitlines()):
        *head, line = line.split("|")
        voice, style = (head + ["caramel-2-female", "normal"][len(head):])[:2]
        start = time.perf_counter()
        path = (out / f"{i:03}.wav").resolve()
        if mode == "stream":
            x = np.concatenate(list(eng.stream(line, voice)))
            sf.write(path, x, 48000, subtype="PCM_16")
            n = len(x) / 48000
        else:
            _, n, _ = eng.generate(line, voice, style=style, output=path, best_of=4 if mode == "best" else 1)
        print(f"{i:03} {n:.2f} s of audio in {time.perf_counter() - start:.1f} s", flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    mode, src, dst, *rest = sys.argv[1:]
    if mode == "tiny":
        tiny(Path(src), Path(dst))
    elif mode == "text":
        text(Path(src), dst)
    elif mode == "real":
        real(Path(src), dst)
    elif mode == "wav":
        wav(Path(src), Path(dst), rest[0], rest[1] if len(rest) > 1 else "bf16")
    else:
        sys.exit(__doc__)
