#!/usr/bin/env python3
"""Reference values for crates/rlx-paradee, made by the authors' code and ONNX Runtime.

  paradee_dump_reference.py --paradee DIR --kokoro DIR fixture OUT
      a small random network written by the authors' own export script, and what ONNX Runtime
      makes of it (tests/fixtures/tiny.safetensors)
  paradee_dump_reference.py --paradee DIR --misaki DIR real CHECKPOINT OUT [TEXTS...]
      OUT/speech.safetensors: the released ONNX files on fixed phonemes and fixed noise
      OUT/phonemes.json: the authors' phonemes for the sentences built in and, a line each, in
      TEXTS, whose names start with the language (en-us, en-gb, hi, fr or es): "released" with
      g2p.onnx as it is, "phonemes" with its network in floats

--paradee is a clone of github.com/sahilmahendrakar/paradee, --kokoro of github.com/hexgrad/kokoro,
--misaki of github.com/hexgrad/misaki. Needs torch, transformers, onnx, onnxruntime, safetensors;
the phonemes also need spacy, en_core_web_sm 3.8.0, num2words and regex.
"""

import argparse
import json
import os
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

OUTPUTS = {
    "lengths": "/Div_output_0",
    "pitch": "/F0_proj/Conv_output_0",
    "filters": "/head/out/Add_output_0",
    "bursts": "/head/out_b/Add_output_0",
}


class Runner:
    """An exported file with its noise as an input and values inside it as outputs."""

    def __init__(self, model, exact):
        import onnx
        import onnxruntime as ort
        from onnx import TensorProto, helper, numpy_helper

        graph = model.graph
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        providers = ["CPUExecutionProvider"]
        self.plain = ort.InferenceSession(model.SerializeToString(), options, providers=providers)
        for node in graph.node:
            node.input[:] = ["noise" if i == "/head/RandomNormalLike_output_0" else i for i in node.input]
        graph.input.append(helper.make_tensor_value_info("noise", TensorProto.FLOAT, [1, None]))
        for name in OUTPUTS.values():
            graph.output.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, None))
        if exact:
            # the small file keeps harmonic numbers, frequencies and windows in 16 bits
            k = np.arange(1, 65, dtype=np.float64)
            values = {
                "head.k_16": k.reshape(1, -1, 1),
                "head.fr_16": np.linspace(0, 12000, 301).reshape(1, -1, 1),
                "onnx::Mul": (2 * np.pi * k).reshape(1, -1, 1),
            }
            for name, size in [("head.st.w2_16", 600), ("head.sb.w2_16", 150)]:
                hann = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(size) / size)
                values[name] = (hann**2).reshape(1, 1, -1)
            for tensor in graph.initializer:
                for name, value in values.items():
                    if tensor.name == name or (name == "onnx::Mul" and tensor.name.startswith("onnx::Mul_")):
                        tensor.CopyFrom(numpy_helper.from_array(value.astype(np.float32), tensor.name))
        self.session = ort.InferenceSession(model.SerializeToString(), options, providers=providers)

    def __call__(self, ids, voice, speed, seed):
        feed = {
            "input_ids": np.array([ids], np.int64),
            "speed": np.array([speed], np.float32),
            "voice": np.array([voice], np.int64),
        }
        size = self.plain.run(None, feed)[0].shape[1]
        noise = np.random.default_rng(seed).standard_normal((1, size), np.float32)
        names = ["waveform", *OUTPUTS.values()]
        found = self.session.run(names, {**feed, "noise": noise})
        out = {name: value.reshape(-1) for name, value in zip(["sound", *OUTPUTS], found)}
        return {**out, "noise": noise[0]}


class Spelling:
    """The network of g2p.onnx in floats. The file rounds what goes into every product to 8 bits,
    with a scale over all words of a sentence, so the same word can come out differently."""

    def __init__(self, file):
        import onnx
        from onnx import numpy_helper

        found = {t.name: numpy_helper.to_array(t) for t in onnx.load(file).graph.initializer}
        self.layers = sum(name.endswith("linear1.bias") for name in found)
        self.w, products = {}, []
        for name, value in found.items():
            if name.endswith("_quantized"):
                name = name[: -len("_quantized")]
                value = (value.astype(np.float32) - found[f"{name}_zero_point"]) * found[f"{name}_scale"]
                if name.startswith("onnx::"):
                    products.append((int(name.split("_")[-1]), value))
            self.w[name] = value
        self.products = [value for _, value in sorted(products, key=lambda p: p[0])]

    def norm(self, x, name):
        x = x - x.mean(-1, keepdims=True)
        return x / np.sqrt((x**2).mean(-1, keepdims=True) + 1e-5) * self.w[f"{name}.weight"] + self.w[f"{name}.bias"]

    def run(self, _, feed):
        w, products = self.w, iter(self.products)
        chars, pad = (np.repeat(feed[k], 3, axis=1) for k in ("chars", "pad"))
        x = w["m.emb.weight"][chars] + w["m.pos.weight"][: chars.shape[1]]
        n, t, d = x.shape
        for i in range(self.layers):
            name = f"m.enc.layers.{i}"
            h = self.norm(x, f"{name}.norm1") @ next(products) + w[f"{name}.self_attn.in_proj_bias"]
            q, k, v = (p.reshape(n, t, 4, d // 4).swapaxes(1, 2) for p in np.split(h, 3, axis=-1))
            a = q @ k.swapaxes(2, 3) / np.sqrt(d // 4)
            a = np.where(pad[:, None, None], -np.inf, a)
            a = np.exp(a - a.max(-1, keepdims=True))
            h = (a / a.sum(-1, keepdims=True) @ v).swapaxes(1, 2).reshape(n, t, d)
            x = x + h @ next(products) + w[f"{name}.self_attn.out_proj.bias"]
            h = np.maximum(self.norm(x, f"{name}.norm2") @ next(products) + w[f"{name}.linear1.bias"], 0)
            x = x + h @ next(products) + w[f"{name}.linear2.bias"]
        return [(self.norm(x, "m.norm") @ next(products) + w["m.out.bias"]).argmax(-1)]


def spelling(paradee, folder):
    """A small random g2p.onnx stored like the published one, its g2p.json, and what the authors'
    code makes of some French with them."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    sys.path.insert(0, str(paradee))
    from paradee.g2p import G2P

    rng = np.random.default_rng(3)
    d, inner, layers = 16, 24, 2
    letters = ["<pad>", "<s1>", "<s2>", "<fr>", "<unk>", "#", *"abcdefghijklmnopqrstuvwxyzé"]
    sounds = ["<blank>", *"abdefiklmnopstuvzˈʁɔ"]
    tensors, nodes = [], []

    def floats(name, *shape, scale=1.0):
        value = (rng.standard_normal(shape) * scale).astype(np.float32)
        tensors.append(numpy_helper.from_array(value, name))

    def rounded(name, shape, kind, scale):
        whole = rng.integers(-127, 128, shape)
        zero = 0 if kind == TensorProto.INT8 else 128
        dtype = np.int8 if kind == TensorProto.INT8 else np.uint8
        tensors.append(helper.make_tensor(f"{name}_scale", TensorProto.FLOAT, [], [scale]))
        tensors.append(helper.make_tensor(f"{name}_zero_point", kind, [], [zero]))
        tensors.append(numpy_helper.from_array((whole + zero).astype(dtype), f"{name}_quantized"))

    def product(owner, a, b):
        at = 300 + len(nodes)
        rounded(f"onnx::MatMul_{at}", (a, b), TensorProto.INT8, 0.01)
        floats(f"{owner}bias", b, scale=0.2)
        inputs = [f"x{at}", f"onnx::MatMul_{at}_quantized"]
        nodes.append(helper.make_node("MatMulInteger", inputs, [f"p{at}"]))
        nodes.append(helper.make_node("Cast", [f"p{at}"], [f"c{at}"], to=TensorProto.FLOAT))
        nodes.append(helper.make_node("Mul", [f"c{at}", "s"], [f"m{at}"]))
        nodes.append(helper.make_node("Add", [f"{owner}bias", f"m{at}"], [f"y{at}"]))

    rounded("m.emb.weight", (len(letters), d), TensorProto.UINT8, 0.02)
    floats("m.pos.weight", 195, d, scale=0.5)
    for i in range(layers):
        layer = f"m.enc.layers.{i}"
        for name in ("norm1", "norm2"):
            floats(f"{layer}.{name}.weight", d)
            floats(f"{layer}.{name}.bias", d, scale=0.2)
        product(f"{layer}.self_attn.in_proj_", d, 3 * d)
        product(f"{layer}.self_attn.out_proj.", d, d)
        product(f"{layer}.linear1.", d, inner)
        product(f"{layer}.linear2.", inner, d)
    floats("m.norm.weight", d)
    floats("m.norm.bias", d, scale=0.2)
    product("m.out.", d, len(sounds))
    graph = helper.make_graph(nodes, "g2p", [], [], tensors)
    file = Path(folder) / "g2p.onnx"
    file.write_bytes(helper.make_model(graph).SerializeToString())

    units = {str(n): "ab"[n % 2] + "dfklm"[n % 5] + "o" for n in range(100)}
    hundreds = {str(100 * n): "san" + "eiou"[n % 4] for n in range(1, 10)}
    data = {
        "vocab": {"in": letters, "out": sounds},
        "numbers": {"fr": {**units, **hundreds, "thousand": "mˈil", "million": "milˈi", "millions": "milˈo"}},
        "lexicon": {"fr": {"w": {"les": "le", "chats": "ʁa"}, "c": {"les\t#\ta": "lez"}}},
    }
    own = G2P.__new__(G2P)
    own.ins, own.outs = letters, sounds
    own.index = {c: i for i, c in enumerate(letters)}
    own.numbers = data["numbers"]
    own.lexicon = {
        lang: (lists["w"], {tuple(k.split("\t")): v for k, v in lists["c"].items()})
        for lang, lists in data["lexicon"].items()
    }
    own.session = Spelling(file)
    texts = [
        "Les amis, les chats et les ânes !",
        "« Cent » fois 12 000 plus 1 201 ou 45 % de quatre-vingts.",
        "incomprehensiblementanticonstitutionnellement tél. 0123456789",
    ]
    cases = [{"text": text, "phonemes": own(text, "fr")} for text in texts]
    print(cases)
    return file.read_bytes(), {"g2p": json.dumps(data), "texts": json.dumps(cases)}


def fixture(paradee, kokoro, out):
    import onnx
    import torch
    from safetensors.numpy import save_file

    scripts = paradee / "training/scripts"
    sys.path[:0] = [str(scripts), str(kokoro)]
    # kokoro's own __init__ loads a phonemizer
    package = types.ModuleType("kokoro")
    package.__path__ = [str(kokoro / "kokoro")]
    sys.modules["kokoro"] = package
    # imported there but not used
    sys.modules.setdefault("attr", types.SimpleNamespace(attr=None))
    import student
    import student_decoder
    import vhead

    student.PRESETS["s"] = (16, 6, 4, 12, 6, 3)
    student.TextStudent.__init__.__defaults__ = tuple(
        {512: 10, 50: 5}.get(d, d) for d in student.TextStudent.__init__.__defaults__
    )
    student_decoder.DEC_PRESETS["A"] = (10, 8, [3, 7, 11])
    source = (scripts / "export_paradee_v1_2.py").read_text()
    source = source.replace("dim=160, blocks=4", "dim=8, blocks=2").split("# 4. ORT")[0]
    seen = []
    voices = ["af_one", "ff_two"]
    letters = "abcdefg .,"
    # the published sizes are written into the authors' classes
    plain_head = vhead.SourceFilterHead2.__init__
    vhead.SourceFilterHead2.__init__ = lambda self, *a, **k: plain_head(self, *a, **{**k, "G": 12, "Gb": 6})
    plain_decoder = student_decoder.StudentDecoder.__init__
    student_decoder.StudentDecoder.__init__ = lambda self, *a, **k: plain_decoder(self, *a, **{**k, "dim_in": 10})
    config = {
        "model_type": "paradee",
        "sample_rate": 24000,
        "n_token": 178,
        "voices": voices,
        "languages": {"af_one": "en-us", "ff_two": "fr-fr"},
        "vocab": {c: i + 1 for i, c in enumerate(letters)},
    }
    torch.manual_seed(0)
    text = student.TextStudent("s+mlp", n_voices=2)
    decoder = vhead.VDecoder(head="v2", dim=8, blocks=2, n_voices=2)
    with torch.no_grad():
        for name, value in text.named_parameters():
            if name.endswith("duration_proj.linear_layer.bias"):
                value.fill_(-0.5)
            if name.endswith("F0_proj.bias"):
                value.fill_(130.0)
            if name.endswith("F0_proj.weight"):
                value.mul_(300.0)
        value = decoder.head.out_b.bias
        value.fill_(-2.0)
    here = os.getcwd()
    with tempfile.TemporaryDirectory() as folder:
        os.chdir(folder)
        os.mkdir("data")
        lines = [json.dumps({"phonemes": p}) for p in ("abc def.", "gab, fed cab.", "a.", "bed.")]
        Path("data/heldout_200.jsonl").write_text("\n".join(lines))
        torch.save({"model": text.state_dict()}, "text.pt")
        torch.save({"model": decoder.state_dict()}, "decoder.pt")
        Path("config.json").write_text(json.dumps(config))
        sys.argv = ["export", "decoder.pt", "--text", "text.pt", "--config", "config.json"]
        sys.argv += ["--out", "out", "--voices", ",".join(voices)]
        exec(compile(source, "export", "exec"), {"__name__": "export", "__file__": str(scripts / "export")})
        small = Path("out/paradee_int8.onnx").read_bytes()
        os.chdir(here)
        speller, texts = spelling(paradee, folder)
    run = Runner(onnx.load_from_string(small), exact=True)
    tensors = {"onnx": np.frombuffer(small, np.uint8), "g2p": np.frombuffer(speller, np.uint8)}
    cases = []
    for i, (phonemes, voice, speed) in enumerate([("abc def.", 0, 1.0), ("gab, fed cab.", 1, 1.4)]):
        ids = [0, *[config["vocab"][c] for c in phonemes], 0]
        for name, value in run(ids, voice, speed, i).items():
            tensors[f"{i}.{name}"] = value
        cases.append({"phonemes": phonemes, "voice": voices[voice], "speed": speed})
    tensors = {k: v.copy() for k, v in tensors.items()}
    metadata = {"config": json.dumps(config), "cases": json.dumps(cases), **texts}
    save_file(tensors, out, metadata)
    print(out, sum(v.nbytes for v in tensors.values()), {k: v.shape for k, v in tensors.items()})


CASES = [
    ("af_heart", 1.0, "hˈaʊ ɑɹ ju tədˈA? ðə kwˈɪk bɹˈWn fˈɑks ʤˈʌmps ˈOvəɹ ðə lˈAzi dˈɔɡ."),
    ("am_puck", 1.0, "hˈaʊ ɑɹ ju tədˈA? ðə kwˈɪk bɹˈWn fˈɑks ʤˈʌmps ˈOvəɹ ðə lˈAzi dˈɔɡ."),
    ("bf_isabella", 1.3, "wˈɒt ə lˈʌvli dˈA, ˌɪznt ɪt?"),
    ("bm_fable", 0.7, "wˈɒt ə lˈʌvli dˈA, ˌɪznt ɪt?"),
    ("hf_alpha", 1.0, "nəmˈʌsteː, ˈaːp kˈɛːseː hɛ̃ː."),
    ("hm_omega", 1.0, "nəmˈʌsteː, ˈaːp kˈɛːseː hɛ̃ː."),
    ("ff_siwis", 1.0, "bɔ̃ʒˈuʁ a tˈus, il fˈɛ bˈo oʒuʁdˈɥi."),
    ("em_alex", 1.0, "bwˈenos dˈias, kˈomo estˈas ˈoj?"),
    ("af_heart", 1.0, "hˈI."),
]


def speech(checkpoint, out):
    import onnx
    from safetensors.numpy import save_file

    config = json.loads((checkpoint / "config.json").read_text())
    vocab, voices = config["vocab"], config["voices"]
    tensors = {}
    for file, exact in [("paradee", False), ("paradee_int8", True), ("paradee_int8", False)]:
        run = Runner(onnx.load(checkpoint / f"onnx/{file}.onnx"), exact)
        for i, (voice, speed, phonemes) in enumerate(CASES):
            ids = [0, *[vocab[c] for c in phonemes if c in vocab], 0]
            for name, value in run(ids, voices.index(voice), speed, i).items():
                if exact or file == "paradee":
                    tensors[f"{file}.{i}.{name}"] = value.copy()
                elif name == "sound":
                    tensors[f"{file}.{i}.released"] = value.copy()
    cases = [{"voice": v, "speed": s, "phonemes": p} for v, s, p in CASES]
    save_file(tensors, out / "speech.safetensors", {"cases": json.dumps(cases)})


# numbers, signs, abbreviations and words in no dictionary
TEXTS = {
    "en-us": [
        "Dr. Smith paid $3.50 for 12 apples on 3/4/2021, didn't he?",
        "The B2B startup's CEO read 1,234 e-mails in the 1990s; it's 50% done.",
        "I've read the book, and I will read it again at 10:30 p.m.",
        "Zyntriqua's flombering was a used-up idea used to fool A.I. fans!",
        "\"Well,\" she said, \"NASA and the FBI object to that object.\"",
        "He came 21st of 105 runners, -3 degrees outside, 3.14159 or so.",
        "[Kokoro](/kˈOkəɹO/) says [never](-1) in [2024](#a#). Call 555-0199...",
        "The live band will live here, close to the close friend's address.",
    ],
    "hi": [
        "नमस्ते, आप कैसे हैं? मैं ठीक हूँ।",
        "भारत की जनसंख्या 1,40,00,000 से अधिक है।यह 2024 की बात है।",
        "उसने १२५ रुपये में 3 किताबें खरीदीं, 50% छूट पर!",
        "मेरा फ़ोन नंबर 9876543210 है और ज़ूम पर मीटिंग 10:30 बजे है।",
    ],
    "fr": [
        "Bonjour, comment allez-vous aujourd'hui ?",
        "La ville compte 12 000 habitants et 71 écoles ; 80 % des élèves viennent à pied.",
        "« L'été 1999 », dit-elle, était très chaud : 38,5 degrés !",
        "Les enfants ont mangé deux cent vingt et une pommes, 1 000 000 de cerises et 5 zorgluches.",
    ],
    "es": [
        "¿Dónde está la biblioteca? ¡Está aquí!",
        "El 15 de mayo de 1987 llegaron 21000 personas y 100 perros.",
        "Me costó 1.250 euros, un 25% menos que en 2020.",
        "Vamos a beber dos grandes vasos de agua, gurrumino bandolizado.",
    ],
}
TEXTS["en-gb"] = TEXTS["en-us"]
SPEAKERS = {"en-us": "af_heart", "en-gb": "bf_isabella", "hi": "hf_alpha", "fr": "ff_siwis", "es": "em_alex"}


def phonemes(paradee, misaki, checkpoint, files, out):
    sys.path[:0] = [str(paradee), str(misaki)]
    from paradee.tts import Paradee

    tts = Paradee(
        model_path=checkpoint / "onnx/paradee_int8.onnx", config_path=checkpoint / "config.json"
    )
    texts = {language: {"built in": lines} for language, lines in TEXTS.items()}
    for file in files:
        language = max((l for l in TEXTS if file.name.startswith(l)), key=len)
        texts[language][file.name] = file.read_text(encoding="utf-8").splitlines()
    released, exact = None, Spelling(paradee / "paradee/data/g2p.onnx")
    found = []
    for language, sets in texts.items():
        voice = SPEAKERS[language]
        for name, lines in sets.items():
            for line in filter(str.strip, lines):
                case = {"voice": voice, "set": name, "text": line}
                for key in ("released", "phonemes"):
                    tts.g2p(voice)
                    released = released or tts._own.session
                    tts._own.session = released if key == "released" else exact
                    case[key] = [tts.phonemize(s, voice) for s in tts._sentences(line)]
                found.append(case)
    (out / "phonemes.json").write_text(json.dumps(found, ensure_ascii=False, indent=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--paradee", type=Path, required=True)
    parser.add_argument("--kokoro", type=Path)
    parser.add_argument("--misaki", type=Path)
    parts = parser.add_subparsers(dest="part", required=True)
    parts.add_parser("fixture").add_argument("out", type=Path)
    part = parts.add_parser("real")
    part.add_argument("checkpoint", type=Path)
    part.add_argument("out", type=Path)
    part.add_argument("texts", type=Path, nargs="*")
    args = parser.parse_args()
    if args.part == "fixture":
        fixture(args.paradee.resolve(), args.kokoro.resolve(), args.out.resolve())
    else:
        args.out.mkdir(parents=True, exist_ok=True)
        speech(args.checkpoint, args.out)
        phonemes(args.paradee.resolve(), args.misaki.resolve(), args.checkpoint, args.texts, args.out)


if __name__ == "__main__":
    main()
