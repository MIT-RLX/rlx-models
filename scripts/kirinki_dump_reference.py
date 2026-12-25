#!/usr/bin/env python3
"""Reference data for rlx-kirinki.

The reference is the authors' published pipeline (huggingface.co/FeanorLabs/Kirinki-110M at
REVISION): kirinki_transcribe.py (windows, TDT search), kirinki_edit_inference.py (tagger) and
offline_itn.py are imported as they are. They call Core ML models, which run on a Mac only, so
this script puts PyTorch models behind the same calls: NeMo's own FastConformer, prediction
network and joint, and transformers' ELECTRA, in f32, with the weights of the .nemo file and
model.safetensors, or with those of the Core ML bundle (4 and 6 bit palettes) made dense.

    kirinki_dump_reference.py tiny    REPO crates/rlx-kirinki/tests/fixtures
    kirinki_dump_reference.py real    REPO OUT.safetensors [--weights nemo|coreml] a.wav ...
    kirinki_dump_reference.py texts   REPO OUT.tsv [--weights nemo|coreml|onnx] a.wav ...
    kirinki_dump_reference.py edit    REPO OUT.tsv lines.txt
    kirinki_dump_reference.py itn     REPO OUT.tsv lines.txt | COUNT
    kirinki_dump_reference.py wer     refs.tsv hyps.tsv ...

REPO is a copy of the model repository. Needs nemo-toolkit[asr] 3.1, transformers, onnxruntime
(for --weights onnx), jiwer and whisper_normalizer. Run it with python -I: the repository's
files are data, and only the three scripts named above are executed.

The mel front end follows the authors' Core ML graph, which is NeMo 1.23's: a window with 257
frequencies, reflected padding and a frame more than NeMo 3 makes.
"""
import importlib.util
import json
import os
import random
import re
import sys
import tarfile
import types
import wave
from pathlib import Path

import numpy as np

REVISION = "1235d822bffaca1bba101d70e9e6ca458c9191cf"
WINDOW = 240000


# ------------------------------------------------------------------------------ weights


def blob(raw, at, dtype, count, bits=None):
    """A tensor of a Core ML weight.bin: the record at 'at' says where its data is."""
    magic = int.from_bytes(raw[at : at + 4], "little")
    assert magic == 0xDEADBEEF, hex(magic)
    size, start = (int.from_bytes(raw[at + k : at + k + 8], "little") for k in (8, 16))
    data = raw[start : start + size]
    if bits is None:
        return np.frombuffer(data, dtype, count).astype(np.float32)
    b = np.unpackbits(np.frombuffer(data, np.uint8), bitorder="little")[: count * bits]
    return (b.reshape(count, bits) << np.arange(bits)).sum(1)


def coreml_weights(folder):
    """The dense f32 tensors of a compiled Core ML model, by the names in its text."""
    raw = (Path(folder) / "weights/weight.bin").read_bytes()
    text = (Path(folder) / "model.mil").read_text()
    out, order = {}, []
    ty = r"tensor<(\w+), \[([\d, ]+)\]>"
    file = r"BLOBFILE\(path = string\(\"[^\"]*\"\), offset = uint64\((\d+)\)\)"
    dims = lambda s: [int(x) for x in s.split(",")]
    for line in text.splitlines():
        name = re.match(rf"\s*{ty} (\w+) = ", line)
        if not name or "BLOBFILE" not in line:
            continue
        key, t = name[3], [(m[1], dims(m[2]), int(m[3])) for m in re.finditer(rf"{ty}\({file}\)", line)]
        if "constexpr_lut_to_dense" in line:
            (kind, shape, a), (_, lut, c) = t
            bits, n = int(kind[4:]), int(np.prod(shape))
            idx = blob(raw, a, None, n, bits).reshape(shape)
            table = blob(raw, c, np.float16, int(np.prod(lut))).reshape(lut)[..., 0]
            groups = table.shape[:-1]
            pick = np.indices(shape)
            pick = [p // (s // g) for p, s, g in zip(pick, shape, groups)]
            out[key] = table[tuple(pick) + (idx,)]
        elif "constexpr_blockwise_shift_scale" in line:
            (_, shape, a), (_, sshape, c) = t
            q = blob(raw, a, np.int8, int(np.prod(shape))).reshape(shape)
            out[key] = q * blob(raw, c, np.float16, int(np.prod(sshape))).reshape(sshape)
        elif t[0][0] in ("fp16", "fp32"):
            kind, shape, a = t[0]
            dt = np.float16 if kind == "fp16" else np.float32
            out[key] = blob(raw, a, dt, int(np.prod(shape))).reshape(shape)
        order.append(key)
    short = lambda k: re.sub(r"_to_fp16(_palettized|_quantized)?$", "", k)
    return {short(k): v for k, v in out.items()}, [short(k) for k in order if k in out]


def f32(x):
    import torch

    return torch.from_numpy(np.array(x, dtype=np.float32))


class Asr:
    """NeMo's modules, called as the authors' script calls its Core ML models."""

    def __init__(self, repo, weights="nemo"):
        import torch

        if not hasattr(torch.jit, "script"):  # gone from torch 2.16; NeMo 3.1 only decorates with it
            torch.jit.script = lambda f=None, *a, **k: f if f else (lambda g: g)
        from nemo.collections.asr.modules import ConformerEncoder, ConvASRDecoder, RNNTDecoder, RNNTJoint
        from nemo.utils import logging

        logging.setLevel(logging.ERROR)
        torch.set_num_threads(4)
        self.torch, repo = torch, Path(repo)
        with tarfile.open(repo / "nemo/kirinki-110m.nemo") as t:
            sd = torch.load(t.extractfile("./model_weights.ckpt"), map_location="cpu", weights_only=True)
        import librosa

        self.window = sd["preprocessor.featurizer.window"]
        self.fb = sd["preprocessor.featurizer.fb"][0]
        fb = librosa.filters.mel(sr=16000, n_fft=512, n_mels=80, fmin=0, fmax=8000, norm="slaney")
        assert np.abs(fb - self.fb.numpy()).max() < 1e-7
        assert (self.window - torch.hann_window(400, periodic=False)).abs().max() < 1e-6
        self.enc = ConformerEncoder(
            feat_in=80, n_layers=17, d_model=512, subsampling="dw_striding", subsampling_factor=8,
            subsampling_conv_channels=256, ff_expansion_factor=4, self_attention_model="rel_pos",
            n_heads=8, xscaling=False, untie_biases=True, conv_kernel_size=9,
            conv_norm_type="batch_norm", pos_emb_max_len=5000,
        )
        self.dec = RNNTDecoder(prednet=dict(pred_hidden=640, pred_rnn_layers=1), vocab_size=1024, blank_as_pad=True)
        self.joint = RNNTJoint(
            jointnet=dict(joint_hidden=640, activation="relu", encoder_hidden=512, pred_hidden=640, dropout=0.2),
            num_classes=1024, num_extra_outputs=5, vocabulary=[str(i) for i in range(1024)],
        )
        self.ctc = ConvASRDecoder(feat_in=512, num_classes=1024, vocabulary=[str(i) for i in range(1024)])
        part = lambda p: {k[len(p) + 1 :]: v for k, v in sd.items() if k.startswith(p + ".")}
        for m, p in ((self.enc, "encoder"), (self.dec, "decoder"), (self.joint, "joint"), (self.ctc, "ctc_decoder")):
            m.load_state_dict(part(p))
            m.eval()
        if weights == "coreml":
            self.use_coreml(repo / "coreml")

    def use_coreml(self, folder):
        torch = self.torch
        t, order = coreml_weights(folder / "Preprocessor.mlmodelc")
        own = dict(self.enc.named_parameters()) | dict(self.enc.named_buffers())
        # the depthwise convolutions have batch norm folded in, the positions are projected
        for i, layer in enumerate(self.enc.layers):
            at = order.index(f"encoder_module_layers_{i}_conv_pointwise_conv2_weight")
            w, b = (n for n in order[at - 2 : at])
            conv, bn = layer.conv.depthwise_conv, layer.conv.batch_norm
            was = conv.weight / torch.sqrt(bn.running_var + bn.eps)[:, None, None] * bn.weight[:, None, None]
            near(f"layer {i} depthwise", t[w], was, 0.4)
            conv.weight.data, conv.bias.data = f32(t.pop(w)), f32(t.pop(b))
            bn.weight.data.fill_(1.0), bn.bias.data.zero_()
            bn.running_mean.zero_(), bn.running_var.fill_(1.0 - bn.eps)
            at = order.index(f"encoder_module_layers_{i}_self_attn_linear_out_weight")
            pos = order[at - 1]
            table = f32(t.pop(pos))[0]  # heads x width x lags
            lin = layer.self_attn.linear_pos
            _, pe = self.enc.pos_enc(torch.zeros(1, 188, 512))
            was = lin(pe)[0].view(375, 8, 64).permute(1, 2, 0)
            near(f"layer {i} positions", table, was, 0.4)
            lin.forward = types.MethodType(
                lambda s, pe, table=table: table[:, :, 188 - (pe.shape[1] + 1) // 2 :][:, :, : pe.shape[1]]
                .permute(2, 0, 1).reshape(1, pe.shape[1], 512), lin)
        names = {("encoder_module_" + k).replace(".", "_"): k for k in own}
        for k in [k for k in t if k.startswith("encoder_module_")]:
            p = own[names[k]]
            near(k, t[k].reshape(p.shape), p, 0.5)
            p.data = f32(t.pop(k)).view(p.shape)
        print("not used of the preprocessor:", {k: v.shape for k, v in t.items()}, file=sys.stderr)
        t, _ = coreml_weights(folder / "Decoder.mlmodelc")
        lstm = self.dec.prediction["dec_rnn"].lstm
        gates = lambda w: np.concatenate([np.split(w, 4)[k] for k in (0, 1, 3, 2)])  # i f o z -> i f z o
        near("embed", t["module_prediction_embed_weight"], self.dec.prediction["embed"].weight, 0.05)
        near("ih", gates(t["concat_1"]), lstm.weight_ih_l0, 0.05)
        near("hh", gates(t["concat_2"]), lstm.weight_hh_l0, 0.05)
        near("bias", gates(t["concat_0"]), lstm.bias_ih_l0 + lstm.bias_hh_l0, 0.05)
        self.dec.prediction["embed"].weight.data = f32(t["module_prediction_embed_weight"])
        lstm.weight_ih_l0.data, lstm.weight_hh_l0.data = f32(gates(t["concat_1"])), f32(gates(t["concat_2"]))
        lstm.bias_ih_l0.data = f32(gates(t["concat_0"]))
        lstm.bias_hh_l0.data.zero_()
        t, _ = coreml_weights(folder / "JointDecision.mlmodelc")
        for k, p in self.joint.named_parameters():
            v = t.pop("joint_module_" + k.replace(".", "_"))
            near(k, v, p, 0.05)
            p.data = f32(v)
        assert not t

    def mel(self, audio, n):
        """Features of 'audio' (zeros after its first n samples) and how many frames count."""
        torch = self.torch
        x = torch.as_tensor(audio)
        x = torch.cat([x[:1], x[1:] - 0.97 * x[:-1]])
        s = torch.stft(x, 512, 160, 400, self.window, center=True, pad_mode="reflect", return_complex=True)
        m = torch.log(self.fb @ (s.real**2 + s.imag**2) + 2.0**-24)
        frames = n // 160 + 1
        v = m[:, :frames]
        mean = v.mean(1, keepdim=True)
        std = torch.sqrt(((v - mean) ** 2).sum(1, keepdim=True) / (frames - 1)) + 1e-5
        m = (m - mean) / std
        m[:, frames:] = 0
        return m[None], frames

    def encode(self, audio, n):
        torch = self.torch
        with torch.no_grad():
            m, frames = self.mel(audio, n)
            e, el = self.enc(audio_signal=m, length=torch.tensor([frames]))
        return m, e, int(el[0])

    # the calls of the authors' script
    def predict(self, x):
        torch = self.torch
        with torch.no_grad():
            if "audio_signal" in x:
                _, e, n = self.encode(x["audio_signal"][0], int(x["audio_length"][0]))
                return {"encoder": e.numpy(), "encoder_length": np.array([n])}
            if "targets" in x:
                h = (torch.as_tensor(x["h_in"]), torch.as_tensor(x["c_in"]))
                y = self.dec.prediction["embed"](torch.as_tensor(x["targets"]).long())
                y, (h, c) = self.dec.prediction["dec_rnn"](y.transpose(0, 1), h)
                return {"decoder": y.permute(1, 2, 0).numpy(), "h_out": h.numpy(), "c_out": c.numpy()}
            e, d = (torch.as_tensor(x[k]).transpose(1, 2) for k in ("encoder_step", "decoder_step"))
            s = self.joint.joint_after_projection(self.joint.project_encoder(e), self.joint.project_prednet(d))
            # the module takes a log softmax on the CPU; it moves no maximum
            s = s[0, 0, 0]
            return {"token_id": s[:1025].argmax().numpy(), "duration": s[1025:].argmax().numpy()}


class OnnxAsr:
    """The authors' int8 files in onnxruntime, with the same features."""

    def __init__(self, repo):
        import onnxruntime as ort

        o = ort.SessionOptions()
        o.intra_op_num_threads = 4
        self.features = Asr(repo)
        self.nets = [ort.InferenceSession(str(Path(repo) / "onnx" / f), o)
                     for f in ("encoder.int8.onnx", "decoder.onnx", "joint_decision.onnx")]

    def predict(self, x):
        enc, dec, joint = self.nets
        if "audio_signal" in x:
            m, frames = self.features.mel(x["audio_signal"][0], int(x["audio_length"][0]))
            e, n = enc.run(None, {"audio_signal": m.numpy(), "length": np.array([frames])})
            return {"encoder": e, "encoder_length": n}
        if "targets" in x:
            kind = np.int64 if "int64" in dec.get_inputs()[0].type else np.int32
            y = dec.run(None, {"targets": x["targets"].astype(kind), "h_in": x["h_in"], "c_in": x["c_in"]})
            return dict(zip(("decoder", "h_out", "c_out"), y))
        y = joint.run(None, x)
        return {"token_id": y[0], "duration": y[2]}


def near(name, a, b, limit):
    """Guard against a wrong decode: 'a' is a rounded copy of 'b'."""
    b = b.detach().numpy() if hasattr(b, "detach") else b
    a = a.numpy() if hasattr(a, "numpy") else a
    err = np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-9)
    assert err < limit, f"{name}: {err}"


class Tagger:
    def __init__(self, repo, weights="nemo"):
        import torch
        from transformers import ElectraForTokenClassification

        self.torch, repo = torch, Path(repo)
        self.onnx = None
        if weights == "onnx":
            import onnxruntime as ort

            self.onnx = ort.InferenceSession(str(repo / "onnx/kirinki_edit.int8.onnx"))
            return
        self.m = ElectraForTokenClassification.from_pretrained(repo / "pytorch_edit", attn_implementation="eager").eval()
        if weights == "coreml":
            t, _ = coreml_weights(repo / "coreml/KirinkiEdit.mlmodelc")
            e = self.m.electra.embeddings
            pos = f32(t.pop("position_embeddings_1"))[0]
            e.position_embeddings.weight.data[: len(pos)] = pos
            e.token_type_embeddings.weight.data[0] = f32(t.pop("token_type_embeddings_1"))[0, 0]
            for k, p in self.m.named_parameters():
                k = k.replace(".", "_")
                if k in t:
                    near(k, t[k], p, 0.6)
                    p.data = f32(t.pop(k))
            assert not t, t.keys()

    def predict(self, x):
        torch = self.torch
        if self.onnx:
            y = self.onnx.run(None, {k: v.astype(np.int64) for k, v in x.items()})[0]
            return {"logits": y}
        with torch.no_grad():
            y = self.m(input_ids=torch.as_tensor(x["input_ids"]).long(), attention_mask=torch.as_tensor(x["attention_mask"]).long())
        return {"logits": y.logits.numpy()}


def authors(repo):
    """The authors' scripts, with nothing behind coremltools."""
    ct = types.ModuleType("coremltools")
    ct.ComputeUnit = types.SimpleNamespace(CPU_AND_NE=0, CPU_ONLY=0, ALL=0)
    sys.modules["coremltools"] = ct
    mods = []
    for name in ("offline_itn", "kirinki_edit_inference", "kirinki_transcribe"):
        spec = importlib.util.spec_from_file_location(name, Path(repo) / f"{name}.py")
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
        mods.append(m)
    return mods


def pipeline(repo, weights="nemo"):
    itn, edit, run = authors(repo)
    tagger = editor(repo, edit, weights)
    p = run.KirinkiCoreMLTranscriber.__new__(run.KirinkiCoreMLTranscriber)
    p.vocab = run._load_vocab(Path(repo) / "coreml")
    p.preprocessor = p.decoder = p.joint = OnnxAsr(repo) if weights == "onnx" else Asr(repo, weights)
    p.editor = tagger
    return p


def editor(repo, edit, weights="nemo"):
    e = edit.KirinkiEditCoreML.__new__(edit.KirinkiEditCoreML)
    e.seq_len, e.delete_threshold = 192, 0.65
    e.tokenizer = edit.WordPieceTokenizer(Path(repo) / "coreml/kirinki_edit_vocab.txt")
    e.model = Tagger(repo, weights)
    return e


def read_wav(path):
    with wave.open(str(path)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2), path
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768


# ------------------------------------------------------------------------------ commands


def option(args, name, default):
    if name in args:
        i = args.index(name)
        v = args[i + 1]
        del args[i : i + 2]
        return v
    return default


def texts(repo, out, *wavs, weights="nemo"):
    p = pipeline(repo, weights)
    with open(out, "w") as f:
        for w in wavs:
            r = p.transcribe_samples(read_wav(w))
            print(Path(w).stem, r.raw_text, r.raw_itn_text, r.text, sep="\t", file=f, flush=True)


def real(repo, out, *wavs, weights="nemo"):
    """Everything between the steps, for the first 15 s of each recording."""
    from safetensors.numpy import save_file

    p, t, meta = pipeline(repo, weights), {}, {"weights": weights, "n": str(len(wavs))}
    a = p.preprocessor
    for i, w in enumerate(wavs):
        x = read_wav(w)
        full = p.transcribe_samples(x)
        meta[f"{i}.raw"], meta[f"{i}.itn"], meta[f"{i}.text"] = full.raw_text, full.raw_itn_text, full.text
        t[f"{i}.whole"] = x
        x = x[:WINDOW]
        pad = np.zeros(WINDOW, np.float32)
        pad[: len(x)] = x
        m, e, n = a.encode(pad, len(x))
        frames = len(x) // 160 + 1
        t[f"{i}.mel"] = m[0, :, :frames].T.contiguous().numpy()
        t[f"{i}.encoder"] = e[0, :, :n].T.contiguous().numpy()
        with a.torch.no_grad():
            s = a.ctc.decoder_layers(e[:, :, :n])[0].T
        t[f"{i}.ctc"] = s.contiguous().numpy()
        toks = p._decode_chunk(x, 0.0)
        t[f"{i}.tokens"] = np.array([k for k, _ in toks], np.int32)
        t[f"{i}.times"] = np.array([round(s / 0.08) for _, s in toks], np.int32)
        # the prediction network's first two outputs, and a joint of each
        z = np.zeros((1, 1, 640), np.float32)
        d = a.predict({"targets": np.array([[1024]]), "h_in": z, "c_in": z})
        t[f"{i}.pred0"] = d["decoder"].reshape(-1).copy()
        words = full.raw_text.split()[:110]
        ids, mask, first = p.editor.tokenizer.encode_words(words)
        y = p.editor.model.predict({"input_ids": np.array([ids]), "attention_mask": np.array([mask])})["logits"][0]
        t[f"{i}.ids"], t[f"{i}.first"] = np.array(ids, np.int32), np.array(first, np.int32)
        t[f"{i}.logits"] = y[: sum(mask)].copy()
        print(i, w, full.raw_text, "->", full.text, sep="\n  ")
    save_file({k: np.ascontiguousarray(v) for k, v in t.items()}, out, meta)


def edit(repo, out, lines, weights="nemo"):
    _, mod, _ = authors(repo)
    e = editor(repo, mod, weights)
    with open(out, "w") as f:
        for l in Path(lines).read_text().splitlines():
            print(l, e.edit(l)[0], e.edit(l, apply_itn=True)[0], sep="\t", file=f)


def itn(repo, out, lines):
    """Pairs for the lines of a file, or for that many sentences made up here."""
    mod, _, _ = authors(repo)
    lines = spoken(int(lines)) if lines.isdigit() else Path(lines).read_text().splitlines()
    with open(out, "w") as f:
        for l in lines:
            print(l, mod.format_offline_itn(l), sep="\t", file=f)


def spoken(count, seed=1):
    """Sentences full of numbers, and of what looks like one."""
    r = random.Random(seed)
    unit = "zero oh one two three four five six seven eight nine".split()
    teen = "ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
    tens = "twenty thirty forty fifty sixty seventy eighty ninety".split()
    nth = "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth twentieth thirtieth".split()
    o = lambda *a: r.choice(a)

    def small():
        return o(o(*unit), o(*teen), o(*tens), o(*tens) + o(" ", " ", "-") + o(*unit[2:]))

    def number():
        k = r.random()
        if k < 0.5:
            return small()
        if k < 0.6:
            return o("nineteen", "twenty") + " " + small()
        if k < 0.7:
            return o("a", "one", o(*unit)) + " " + o("hundred", "thousand", "million", "billion")
        if k < 0.85:
            return small() + " " + o("hundred", "thousand") + o(" ", " and ") + small()
        return " ".join(o(small(), o("hundred", "thousand", "million")) for _ in range(r.randint(2, 6)))

    digits = lambda n: o(" ", " ", "-", ", ").join(o(*unit) for _ in range(n))
    code = lambda: o(digits(r.randint(1, 9)), small() + " " + small(), o(*unit) + " oh " + o(*unit), number())
    name = lambda: o("sam", "Maria", "the", "back", "example", "our-site", "look", "kirinki", "you", "test_2")
    end = "com org net io ai dev py rs json co md".split()
    word = lambda: o("meet", "me", "it costs", "about", "and", "we", "um", "is", "in", "to", "or", "of", "then",
                     "the", "at", "around", "by", "until", "before", "after", "No", "Actually", "from")
    after = "minutes seconds hours miles feet people percent days dollars GB px st am o'clock".split()
    kinds = [
        lambda: f"{name()} at {name()} dot {o(*end)}",
        lambda: f"{name()} dot {o(name() + ' dot ', '')}{o(*end)}",
        lambda: f"{o('Doctor', 'doctor', 'The Doctor')} {o('Smith', 'O' + chr(39) + 'Brien', 'who')}",
        lambda: digits(10),
        lambda: f"{o('call', 'Text', 'my number is', 'phone', 'dial', 'fax is')} {digits(7)}",
        lambda: f"{o('hash', 'pound')} {code()}",
        lambda: f"{o('invoice', 'Order', 'ticket', 'pin', 'port', 'code', 'ext', 'case')} {o('', 'number ', 'hash ', 'pound ')}{code()}",
        lambda: f"{o('Q', 'q')} {o(*unit)}",
        lambda: f"{o('version', 'Step', 'gate', 'floor', 'room', 'part', 'chapter')} {number()}{o('', ' point ' + digits(2))}",
        lambda: f"{o('v', 'V')} {number()}{o('', ' point ' + digits(r.randint(1, 3)), ' point ' + small())}",
        lambda: f"{number()} point {o(digits(r.randint(1, 4)), small())}{o('', ' percent')}",
        lambda: f"{number()} percent",
        lambda: f"{number()} {o('dollar', 'dollars')}{o('', ' and ' + small() + ' cents', ' ' + small() + ' cents')}",
        lambda: f"{number()} point {o(*unit)} {o('thousand', 'million', 'billion')} {o('dollars', 'people')}",
        lambda: f"{o(*unit, 'ten', 'eleven', 'twelve')} {o('oh ' + o(*unit), small(), '')} {o('am', 'p.m.', 'a.m', 'PM', 'pm,')}",
        lambda: f"{o('at', 'Around', 'by', 'until', 'till', 'before', 'after')} {o(*unit, 'eleven')} {o('oh ' + o(*unit), small())} {o('', '', *after)}",
        lambda: f"{o('at', 'around')} {o(*unit)}{o('', '.', ',', ' and', '?')}",
        lambda: f"{code()} {o('Main', 'Old Oak', 'main', 'Fifth')} {o('Street', 'Ave', 'St', 'Road', 'Parkway', 'house')}",
        lambda: digits(r.randint(2, 9)) + o("", " " + o(*after)),
        lambda: f"{o('January', 'may', 'June', 'december')} {o('', 'the ')}{o(o(*nth), o(*tens) + o(' ', '-') + o(*nth))}",
        lambda: f"{o(*tens)}{o(' ', '-')}{o(*nth)}",
        lambda: number() + o("", " " + o(*after)),
        lambda: f"{o(*unit)} {o('or', 'to')} {number()}",
        lambda: f"{name()} slash {o(name(), '12', 'users', 'no', 'api')}",
    ]
    for _ in range(count):
        parts = [o(o(*kinds)(), o(*kinds)(), word()) for _ in range(r.randint(1, 5))]
        yield re.sub(" +", " ", o(" ", " ", ", ").join(parts)).strip() + o("", ".", "?")


def wer(refs, *hyps):
    """Word error rates with the Open ASR leaderboard's normaliser, and in plain lower case."""
    import jiwer
    from whisper_normalizer.english import EnglishTextNormalizer

    norm = EnglishTextNormalizer()
    plain = lambda s: re.sub(r"[^a-z0-9' ]", "", s.lower().replace("-", " "))
    table = lambda p: dict(l.split("\t", 1) for l in Path(p).read_text().splitlines() if "\t" in l)
    want = table(refs)
    for h in hyps:
        got = table(h)
        keys = [k for k in want if k in got]
        for c in range(max(v.count("\t") + 1 for v in got.values())):
            col = [got[k].split("\t")[c] for k in keys]
            rate = lambda f: 100 * jiwer.wer([f(want[k]) for k in keys], [f(x) for x in col])
            print(f"{h} column {c + 1}: {rate(norm):.2f} % normalised, {rate(plain):.2f} % plain, {len(keys)} recordings")


def tiny(repo, folder):
    """Random networks of the published kinds in small, with what they give."""
    import tempfile

    import librosa
    import torch
    from safetensors.numpy import save_file

    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda f=None, *a, **k: f if f else (lambda g: g)
    from nemo.collections.asr.modules import ConformerEncoder, ConvASRDecoder, RNNTDecoder, RNNTJoint
    from transformers import ElectraConfig, ElectraForTokenClassification

    _, edit_, run = authors(repo)
    folder = Path(folder)
    torch.set_num_threads(1)
    blank, d = 10, 32
    names = [str(i) for i in range(blank)]
    torch.manual_seed(7)
    enc = ConformerEncoder(
        feat_in=80, n_layers=2, d_model=d, subsampling="dw_striding", subsampling_factor=8,
        subsampling_conv_channels=8, ff_expansion_factor=1, self_attention_model="rel_pos", n_heads=4,
        xscaling=False, untie_biases=True, conv_kernel_size=9, conv_norm_type="batch_norm", pos_emb_max_len=500,
    )
    dec = RNNTDecoder(prednet=dict(pred_hidden=d, pred_rnn_layers=1), vocab_size=blank, blank_as_pad=True)
    joint = RNNTJoint(
        jointnet=dict(joint_hidden=d, activation="relu", encoder_hidden=d, pred_hidden=d, dropout=0.2),
        num_classes=blank, num_extra_outputs=5, vocabulary=names,
    )
    ctc = ConvASRDecoder(feat_in=d, num_classes=blank, vocabulary=names)
    t = {}
    with torch.no_grad():
        for layer in enc.layers:
            bn = layer.conv.batch_norm
            for p in (bn.weight, bn.running_var):
                p.uniform_(0.5, 2.0)
            for p in (bn.bias, bn.running_mean, layer.self_attn.pos_bias_u, layer.self_attn.pos_bias_v):
                p.normal_(0, 0.3)
        for m, p in ((enc, "encoder"), (dec, "decoder"), (joint, "joint"), (ctc, "ctc_decoder")):
            m.eval()
            for k, v in m.state_dict().items():
                if v.dtype == torch.float32:
                    t[f"{p}.{k}"] = v.numpy()
        # features that the test can compute itself
        frames = 320
        mel = [[np.sin(0.1 * i * (b + 1)) + np.cos(0.03 * i * i + b) for i in range(frames)] for b in range(80)]
        mel = torch.from_numpy(np.array(mel, np.float32))[None]
        for name, n in (("long", 320), ("short", 93)):
            e, el = enc(audio_signal=mel, length=torch.tensor([n]))
            t[f"out.{name}"] = e[0, :, : int(el[0])].T.contiguous().numpy()
        e, _ = enc(audio_signal=mel, length=torch.tensor([frames]))
        t["out.ctc"] = ctc.decoder_layers(e)[0].T.contiguous().numpy()

    steps = []

    class Net:
        def predict(self, x):
            if "audio_signal" in x:
                return {"encoder": e.numpy(), "encoder_length": np.array([e.shape[2]])}
            if "targets" in x:
                self.torch, self.dec = torch, dec
                return Asr.predict(self, x)
            with torch.no_grad():
                a, b = (torch.as_tensor(x[k]).transpose(1, 2) for k in ("encoder_step", "decoder_step"))
                s = joint.joint_after_projection(joint.project_encoder(a), joint.project_prednet(b))[0, 0, 0]
            y = {"token_id": s[: blank + 1].argmax().numpy(), "duration": s[blank + 1 :].argmax().numpy()}
            steps.append((int(y["token_id"]), int(y["duration"])))
            return y

    run.BLANK_ID, run.DECODER_HIDDEN = blank, d
    p = run.KirinkiCoreMLTranscriber.__new__(run.KirinkiCoreMLTranscriber)
    p.preprocessor = p.decoder = p.joint = Net()
    out = joint.joint_net[2]
    for _ in range(20000):  # a joint that does everything the search has a rule for
        with torch.no_grad():
            mean = joint.project_encoder(e.transpose(1, 2))[0].relu().mean(0)
            out.weight.normal_(0, 5), out.bias.normal_(0, 1).sub_(out.weight @ mean)
        steps.clear()
        toks = p._decode_chunk(np.zeros(1000, np.float32), 0.0)
        times = [s for _, s in toks]
        full = any(times.count(s) == 10 for s in times[:-10])
        kinds = {(k == blank, min(d, 2)) for k, d in steps}
        if full and len(kinds) >= 5 and len({k for k, _ in toks}) > 3 and len(steps) < 90:
            break
    print("search:", steps)
    t["out.tokens"] = np.array([k for k, _ in toks], np.int32)
    t["out.times"] = np.array([round(s / 0.08) for _, s in toks], np.int32)

    # a third of a second through the mel front end
    a = Asr.__new__(Asr)
    a.torch, a.window = torch, torch.hann_window(400, periodic=False)
    a.fb = torch.from_numpy(librosa.filters.mel(sr=16000, n_fft=512, n_mels=80, fmin=0, fmax=8000, norm="slaney"))
    x = np.zeros(WINDOW, np.float32)
    n = 5000
    x[:n] = [np.sin(0.0001 * i * i) * 0.3 + np.sin(1.7 * i) * 0.01 for i in range(n)]
    m, k = a.mel(x, n)
    t["out.mel"] = m[0, :, :k].T.contiguous().numpy()
    save_file({k: np.ascontiguousarray(v) for k, v in t.items()}, folder / "asr.safetensors")
    os.chmod(folder / "asr.safetensors", 0o644)

    pieces = "the a so ##o um ##m , . ? ! ' don t re ##al ##ly eight seven actually i mean e ##e ss ##s x ##y ##yy $"
    pieces = pieces.split() + [chr(0x2014), chr(0x65E5), chr(0x672C)]
    vocab = ["[PAD]"] + [f"[unused{i}]" for i in range(99)] + ["[UNK]", "[CLS]", "[SEP]", "[MASK]"] + pieces
    cfg = ElectraConfig(
        vocab_size=len(vocab) + 5, embedding_size=64, hidden_size=d, num_hidden_layers=2, num_attention_heads=2,
        intermediate_size=64, max_position_embeddings=192, num_labels=16, layer_norm_eps=1e-12,
    )
    model = ElectraForTokenClassification._from_config(cfg, attn_implementation="eager").eval()
    with torch.no_grad():
        for v in model.parameters():
            v.mul_(8 if v.dim() == 2 else 1)
    with tempfile.TemporaryDirectory() as f:
        (Path(f) / "v").write_text("\n".join(vocab) + "\n")
        tok = edit_.WordPieceTokenizer(Path(f) / "v")
    lines = [
        "Um, so the eight. Don't really!",
        f"Uhm SOO umm {chr(0x65E5)}{chr(0x672C)} re{chr(0x2014)}al $a x{chr(0x200B)}yyy {chr(0xC9)}{chr(0xE9)} {chr(0xDF)}e xz",
        f"{chr(0x301)} {chr(0xFFFD)} a{chr(0)}a . ?!",
        " ".join(["really", "the,"] * 60),
        "a" * 101 + " a " + "x" + "y" * 99,
        "a" * 99 + " " + ". " * 188 + "really really",
    ]
    t = {k: v.numpy().copy() for k, v in model.state_dict().items() if v.dtype == torch.float32}
    for i, l in enumerate(lines):
        ids, mask, first = tok.encode_words(l.split())
        t[f"out.{i}.ids"], t[f"out.{i}.first"] = np.array(ids[: sum(mask)], np.int32), np.array(first, np.int32)
        if i in (0, 3):
            with torch.no_grad():
                y = model(input_ids=torch.tensor([ids]), attention_mask=torch.tensor([mask])).logits[0]
            t[f"out.{i}.scores"] = y[: sum(mask)].numpy().copy()
    save_file(t, folder / "edit.safetensors", {"vocab": "\n".join(vocab), "lines": "\n".join(lines)})
    os.chmod(folder / "edit.safetensors", 0o644)
    itn(repo, folder / "itn.tsv", "700")


COMMANDS = dict(tiny=tiny, real=real, texts=texts, edit=edit, itn=itn, wer=wer)

if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or args[0] not in COMMANDS:
        sys.exit(__doc__)
    weights = option(args, "--weights", None)
    COMMANDS[args[0]](*args[1:], **({"weights": weights} if weights else {}))
