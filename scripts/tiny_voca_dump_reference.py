#!/usr/bin/env python3
"""Reference values for rlx-tiny-voca, from the authors' own code.

Needs torch, numpy, safetensors and two source trees:
  github.com/n4ze3m/tiny-voca  at f55334983d4fbce523bb51b0bc01e190f3453b40
  github.com/n4ze3m/dizione    at 8cd889e4de7be6bd1dd2e6891344a0729fa14dd4

  tiny_voca_dump_reference.py --voca DIR --dizione DIR fixture OUT.safetensors
      a tiny random model with its inputs and outputs, for the offline tests
  tiny_voca_dump_reference.py --voca DIR --dizione DIR real CHECKPOINT OUT_DIR [TEXTS ...]
      phonemes.json and speech.safetensors of the released checkpoint; TEXTS are
      files with one text a line, added to the ones below
"""

import argparse
import json
import math
import os
from pathlib import Path
import random
import sys

TEXTS = [
    "Hello world.",
    "The quick brown fox jumps over the lazy dog, and nobody was surprised.",
    "Dr. Smith's flight, BA2490, leaves at 7:45 p.m. on March 3rd, 2026.",
    "It cost $1,234.56, which is about 12% more than last year!",
    "Can you read this sentence out loud, or would you rather listen to it?",
    "She sells sea shells by the sea shore; the shells she sells are surely sea shells.",
    "I read the book yesterday, and I will read it again tomorrow.",
    "The wind was so strong that he had to wind the rope twice.",
    "NASA launched the satellite from Florida at dawn.",
    "\"Go!\" she said. He didn't move.",
    "Please email support@example.com or visit www.example.com/help for details.",
    "Preheat the oven to 350 °F and bake for 25-30 minutes.",
    "Mr. Vandenbroucke and Ms. Szymanowska met in Reykjavik.",
    "The microservices were containerized, autoscaled and thoroughly blorftangled.",
    "Yes.",
]

SPEECH = [
    # text, voice, speed, pitch shift, pitch range
    ("Hello world.", "F2", 1.0, 0.0, 1.0),
    ("The quick brown fox jumps over the lazy dog, and nobody was surprised.", "F2", 1.0, 0.0, 1.0),
    ("The quick brown fox jumps over the lazy dog, and nobody was surprised.", "M2", 1.0, 0.0, 1.0),
    ("Can you read this sentence out loud, or would you rather listen to it?", "M2", 1.5, 0.1, 1.6),
    ("She sells sea shells by the sea shore; the shells she sells are surely sea shells.", "F2", 0.7, -0.15, 0.0),
    ("Dr. Smith's flight, BA2490, leaves at 7:45 p.m. on March 3rd, 2026.", "F2", 1.0, 0.0, 1.0),
    ("Yes.", "M2", 1.0, 0.0, 1.0),
]


def utterance(torch, model, tokens, stress, voice, speed, shift, spread, seed):
    """Every value compared by the tests, for one utterance."""
    heads = {}
    hooks = [
        getattr(model.vocoder, name).register_forward_hook(lambda _, __, y, name=name: heads.__setitem__(name, y[0]))
        for name in ("harmonic", "noise")
    ]
    ids = torch.tensor([tokens])
    with torch.no_grad():
        audio, _, details = model.synthesize(
            ids, torch.tensor([stress]), torch.tensor([len(tokens)]), torch.tensor([voice]), speed, shift, seed, spread
        )
    for hook in hooks:
        hook.remove()
    return {
        "ids": torch.tensor(tokens, dtype=torch.float32),
        "stress": torch.tensor(stress, dtype=torch.float32),
        "options": torch.tensor([voice, speed, shift, spread, seed], dtype=torch.float32),
        "durations": details["durations"][0].float(),
        "prosody": details["prosody"][0].contiguous(),
        "harmonic": heads["harmonic"].contiguous(),
        "noise": heads["noise"].contiguous(),
        "audio": audio[0].contiguous(),
    }


def fixture(out):
    import torch
    from safetensors.torch import save_file
    from tiny_voca.config import Config
    from tiny_voca.model import TinyVoca

    torch.manual_seed(23)
    config = Config(
        channels=16, heads=2, feedforward=24, kernel=3, encoder_layers=1, prosody_layers=1, acoustic_layers=1,
        predictor_channels=8, cep_causal=12, cep_anti=4, noise_cep=8, max_frames=400, max_tokens=80,
    )  # fmt: skip
    model = TinyVoca(config).eval()
    with torch.no_grad():
        for head in (model.vocoder.harmonic, model.vocoder.noise):
            head.weight.normal_(std=0.05)
        model.duration.out.weight.normal_(std=0.3)
        model.duration.out.bias.copy_(torch.tensor([math.log1p(4), 0.3]))
    tensors = {f"model.{k}": v.contiguous() for k, v in model.state_dict().items()}
    ids = [1, 36, 43, 40, 62, 3, 41, 58, 40, 23, 6, 3, 21, 45, 30, 7, 2]
    stress = [0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 2, 0, 0, 0]
    for i, (voice, speed, shift, spread) in enumerate([(0, 1.0, 0.0, 1.0), (1, 0.6, 0.2, 1.8), (0, 2.5, -0.1, 0.0)]):
        for name, value in utterance(torch, model, ids, stress, voice, speed, shift, spread, 5 + i).items():
            tensors[f"case{i}.{name}"] = value

    # the unknown-word model: embeddings, two GRU layers and a linear layer, as in dizione's g2p.py
    letters, symbols, width, hidden = "abcdefghijklmnopqrstuvwxyz'", ["AH0", "AH1", "B", "K", "T"], 6, 5
    embed, slot = torch.randn(len(letters) + 1, width), torch.randn(2, width)
    gru = torch.nn.GRU(width, hidden, 2, bidirectional=True, batch_first=True)
    linear = torch.nn.Linear(2 * hidden, len(symbols) + 1)
    tensors.update({f"g2p.gru__{k}": v.detach().contiguous() for k, v in gru.named_parameters()})
    tensors.update({"g2p.embed__weight": embed, "g2p.slot": slot})
    tensors.update({f"g2p.out__{k}": v.detach().contiguous() for k, v in linear.named_parameters()})
    for word in ("tabby", "incomprehensibilities's"):
        x = embed[torch.tensor([letters.index(c) + 1 for c in word])][:, None] + slot[None]
        with torch.no_grad():
            tensors[f"word.{word}"] = linear(gru(x.reshape(1, -1, width))[0])[0].contiguous()
    settings = {"letters": letters, "symbols": symbols, "width": width, "hidden": hidden, "convs": 0, "layers": 2, "slots": 2}
    save_file(tensors, out, {"config": json.dumps(config.to_dict()), "g2p": json.dumps(settings)})
    print(f"{out}: {os.path.getsize(out)} bytes")


def real(checkpoint, out, files):
    import torch
    from safetensors.torch import save_file
    import dizione
    from dizione.symbols import SYMBOLS
    from tiny_voca.config import Config
    from tiny_voca.infer import finished, sentences
    from tiny_voca.model import TinyVoca

    out.mkdir(parents=True, exist_ok=True)
    texts = TEXTS + [line for f in files for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = []
    for text in texts:
        try:
            phones = dizione.phonemize(text)
            rows.append({"text": text, "ids": list(phones.ids), "stress": list(phones.stress)})
        except ValueError:
            rows.append({"text": text, "ids": [], "stress": []})
    # words that are not in the dictionary: compounds, endings and invented spellings
    engine = dizione.get()
    draw = random.Random(1)
    known = sorted(w for w in engine.lexicon if w.isalpha() and w.isascii())
    words = set()
    while len(words) < 3000:
        kind = draw.randrange(4)
        a, b = draw.choice(known), draw.choice(known)
        if kind == 0:
            word = a + b
        elif kind == 1:
            word = a + draw.choice(["s", "es", "ed", "ing", "er", "ly", "ness", "less", "'s", "able", "ish", "y"])
        elif kind == 2:
            word = draw.choice(["un", "re", "pre", "anti", "non", "over", "micro", "mis"]) + a
        else:
            word = a[: draw.randint(2, 5)] + b[-draw.randint(2, 5) :]
        if word not in engine.lexicon and len(word) < 32:
            words.add(word)
    guesses = [{"word": w, "phones": engine.word(w)[0]} for w in sorted(words)]
    cuts = [{"text": t, "sentences": sentences(finished(t))} for t in texts]
    data = {"symbols": list(SYMBOLS), "texts": rows, "words": guesses, "sentences": cuts}
    (out / "phonemes.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    state = torch.load(checkpoint / "tiny-voca.pt", map_location="cpu", weights_only=True)
    config = Config.from_dict(state["config"])
    model = TinyVoca(config)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    tensors = {}
    for i, (text, voice, speed, shift, spread) in enumerate(SPEECH):
        phones = dizione.phonemize(text)
        case = utterance(torch, model, list(phones.ids), list(phones.stress), config.speakers.index(voice), speed, shift, spread, i)
        tensors.update({f"case{i}.{name}": value for name, value in case.items()})
    save_file(tensors, out / "speech.safetensors")
    print(f"{len(rows)} texts, {len(guesses)} words, {len(SPEECH)} utterances in {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--voca", type=Path, required=True)
    parser.add_argument("--dizione", type=Path, required=True)
    parts = parser.add_subparsers(dest="mode", required=True)
    parts.add_parser("fixture").add_argument("out", type=Path)
    part = parts.add_parser("real")
    part.add_argument("checkpoint", type=Path)
    part.add_argument("out", type=Path)
    part.add_argument("texts", type=Path, nargs="*")
    args = parser.parse_args()
    sys.path[:0] = [str(args.voca / "src"), str(args.dizione / "src")]
    if args.mode == "fixture":
        fixture(args.out)
    else:
        os.environ["DIZIONE_DATA"] = str(args.checkpoint / "phonemizer")
        real(args.checkpoint, args.out, args.texts)


if __name__ == "__main__":
    main()
