#!/usr/bin/env python3
"""transformers references for crates/rlx-bart.

  bart_dump_reference.py tiny OUT_DIR
      One randomly initialised model per variant with its outputs, as
      OUT_DIR/<variant>.safetensors (crates/rlx-bart/tests/fixtures). Weights
      are stored under "w.<name>", references under other names, config.json in
      the metadata.
  bart_dump_reference.py real MODEL_DIR OUT.safetensors [--single] [--src LANG --tgt LANG]
      References from a real checkpoint for tests/real_parity.rs. --single
      keeps the reference in float32, which halves the memory it takes. --src
      and --tgt are mBART language codes.

Needs torch and transformers (written against 5.27), and sentencepiece with
protobuf for a checkpoint that only has sentencepiece.bpe.model.
"""

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer, PreTrainedTokenizerFast, pipeline
from transformers import BartForConditionalGeneration, BartForSequenceClassification, MBartForConditionalGeneration

BASE = {
    "vocab_size": 64,
    "d_model": 24,
    # generate() sizes its cache by encoder_layers, so the decoder cannot be deeper.
    "encoder_layers": 3,
    "decoder_layers": 2,
    "encoder_attention_heads": 3,
    "decoder_attention_heads": 4,
    "encoder_ffn_dim": 20,
    "decoder_ffn_dim": 28,
    "max_position_embeddings": 80,
    "bos_token_id": 0,
    "pad_token_id": 1,
    "eos_token_id": 2,
    "decoder_start_token_id": 2,
    "is_encoder_decoder": True,
}

VARIANTS = {
    "bart": (
        BartForConditionalGeneration,
        {"model_type": "bart", "activation_function": "gelu", "architectures": ["BartForConditionalGeneration"]},
    ),
    "bart_cls": (
        BartForSequenceClassification,
        {
            "model_type": "bart",
            "activation_function": "gelu",
            "architectures": ["BartForSequenceClassification"],
            "id2label": {"0": "contradiction", "1": "neutral", "2": "entailment"},
            "label2id": {"contradiction": 0, "neutral": 1, "entailment": 2},
        },
    ),
    "mbart": (
        MBartForConditionalGeneration,
        {
            "model_type": "mbart",
            "activation_function": "relu",
            "architectures": ["MBartForConditionalGeneration"],
            "scale_embedding": True,
            "normalize_before": True,
            "add_final_layer_norm": True,
        },
    ),
}

# name -> generate() arguments; the Rust test spells out the same table.
SETTINGS = {
    "greedy": {"num_beams": 1},
    "greedy_forced": {
        "num_beams": 1,
        "forced_bos_token_id": 9,
        # Equal scores: argmax takes the first. Under beam search the choice
        # would be up to how torch.topk orders ties.
        "forced_eos_token_id": [2, 7],
        "min_length": 6,
        "no_repeat_ngram_size": 3,
    },
    "beam4": {"num_beams": 4},
    "beam4_cnn": {
        "num_beams": 4,
        "length_penalty": 2.0,
        "early_stopping": True,
        "no_repeat_ngram_size": 2,
        "min_length": 5,
        "forced_bos_token_id": 0,
        "forced_eos_token_id": 2,
    },
    "beam2_never": {
        "num_beams": 2,
        "early_stopping": "never",
        "length_penalty": 0.5,
        "forced_eos_token_id": 7,
        "decoder_start_token_id": 11,
    },
}
NEW_TOKENS = 12


def load(cls, path):
    model, info = cls.from_pretrained(path, dtype=torch.float32, output_loading_info=True)
    # transformers leaves the bias at zero when a checkpoint has none.
    missing = set(info["missing_keys"]) - {"final_logits_bias"}
    assert not missing and not info["mismatched_keys"], info
    return model.eval()


def tiny_model(variant, seed):
    torch.manual_seed(seed)
    cls, extra = VARIANTS[variant]
    config = BASE | extra
    kwargs = {k: v for k, v in config.items() if k not in ("model_type", "id2label", "label2id")}
    model = cls(cls.config_class(**kwargs))
    state = {k: v.detach().clone().contiguous() for k, v in model.state_dict().items()}
    for k in ["lm_head.weight", "model.encoder.embed_tokens.weight", "model.decoder.embed_tokens.weight"]:
        state.pop(k, None)
    # The default init barely attends; make position and content matter.
    for k in state:
        if ".q_proj.weight" in k or ".k_proj.weight" in k:
            state[k] = state[k] * 20
        elif k.endswith("proj.weight") or ".fc" in k:
            state[k] = state[k] * 12
        elif "embed_positions" in k or "shared" in k:
            state[k] = state[k] * (10 if variant != "mbart" else 6)
        elif "layer_norm" in k or "layernorm" in k:
            state[k] = state[k] + 0.2 * torch.randn_like(state[k])
        elif k.endswith(".bias") or k == "final_logits_bias":
            state[k] = 0.3 * torch.randn_like(state[k])
    if variant == "mbart":
        # An own head, which transformers prefers to the tied one.
        state["lm_head.weight"] = 0.6 * torch.randn_like(state["model.shared.weight"])
    # Go through from_pretrained, so transformers' own loading rules apply.
    with tempfile.TemporaryDirectory() as d:
        save_file(state, f"{d}/model.safetensors", metadata={"format": "pt"})
        Path(d, "config.json").write_text(json.dumps(config))
        model = load(cls, d)
    if variant != "bart_cls":
        assert torch.equal(model.lm_head.weight, model.model.shared.weight) == (variant != "mbart")
    return config, state, model


def tiny_outputs(variant, model):
    g = torch.Generator().manual_seed(7)
    out = {}
    lens = [9, 5, 7]
    ids = torch.ones(3, 9, dtype=torch.long)
    mask = torch.zeros(3, 9, dtype=torch.long)
    for i, n in enumerate(lens):
        ids[i, :n] = torch.randint(3, 64, (n,), generator=g)
        ids[i, n - 1] = 2
        mask[i, :n] = 1
    if variant == "bart_cls":
        for i in range(3):
            # </s></s> between a pair, as RoBERTa's template has it.
            ids[i, 0], ids[i, 2], ids[i, 3] = 0, 2, 2
        out["ids"], out["mask"] = ids, mask
        out["class_logits"] = model.double()(input_ids=ids, attention_mask=mask).logits
        return out
    out["ids"], out["mask"] = ids, mask
    for name, s in SETTINGS.items():
        out[f"gen.{name}"] = model.generate(
            input_ids=ids, attention_mask=mask, max_new_tokens=NEW_TOKENS, do_sample=False, **s
        )
    # In double precision, so the reference adds no rounding of its own.
    model = model.double()
    out["hidden"] = model.model.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
    out["hidden_nomask"] = model.model.encoder(input_ids=ids).last_hidden_state
    # Up to the last learned position.
    long = torch.randint(3, 64, (1, 80), generator=g)
    out["long_ids"] = long
    out["long_hidden"] = model.model.encoder(input_ids=long).last_hidden_state
    # Past the 32 and 64 cache rows the Rust decoder grows through.
    dec = torch.randint(3, 64, (3, 80), generator=g)
    dec[:, 0] = 2
    out["dec_ids"] = dec
    out["logits"] = model(input_ids=ids, attention_mask=mask, decoder_input_ids=dec).logits
    return out


def tiny(out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    for i, variant in enumerate(VARIANTS):
        # A random model rarely ends a sequence; take the first seed where the
        # searches both stop early and run to the limit.
        for seed in range(1000 * i, 1000 * i + 400):
            config, state, model = tiny_model(variant, seed)
            with torch.no_grad():
                out = tiny_outputs(variant, model)
            if variant == "bart_cls":
                break
            gen = [out[f"gen.{n}"] for n in SETTINGS]
            early = [(g[:, 1:-1] == 2).any(1) for g in gen]
            distinct = min(len(set(g.flatten().tolist())) for g in gen) >= 7
            if distinct and sum(e.any() for e in early) >= 3 and any((~e).any() for e in early[2:]):
                break
        else:
            raise SystemExit(f"{variant}: no suitable seed")
        tensors = {f"w.{k}": v for k, v in state.items()}
        for k, v in out.items():
            tensors[k] = v.float().contiguous().clone() if v.is_floating_point() else v.to(torch.int32)
        path = out_dir / f"{variant}.safetensors"
        save_file(tensors, path, metadata={"config": json.dumps(config)})
        print(f"{path}: seed {seed}, {path.stat().st_size} bytes")
        for k in out:
            if k.startswith("gen."):
                print("  ", k, out[k].tolist())


ARTICLES = [
    "The city council voted on Tuesday to close the old harbour bridge to cars from next spring, after engineers "
    "found cracks in two of its steel supports. The bridge, which opened in 1931, carries about 14,000 vehicles a "
    "day between the market district and the northern suburbs. Buses, cyclists and pedestrians will still be able "
    "to cross while repairs are carried out. Officials said the work would take at least eighteen months and cost "
    "an estimated 42 million euros, most of it paid by the national government. Shop owners near the bridge said "
    "they feared losing customers and asked for lower rents during the closure. \"We understand that safety comes "
    "first, but nobody has told us how people are supposed to reach us,\" said Maria Lind, who has run a bakery on "
    "the northern side for twenty years. The council promised a free shuttle boat across the harbour every ten "
    "minutes. A second vote on the detailed plan is expected in January, and residents can send comments until the "
    "end of the year.",
    "Scientists have found that a small group of sea otters living off the coast of California is helping to "
    "protect salt marshes from erosion. The animals eat large numbers of striped shore crabs, which dig burrows and "
    "feed on the roots of marsh plants. Where otters returned, the banks of tidal creeks wore away up to 90 percent "
    "more slowly than before, according to a study that followed the estuary for more than a decade. \"It would cost "
    "millions of dollars to rebuild these creek banks and restore these marshes,\" one of the authors said. \"The "
    "otters are stabilising them for free in exchange for an all-you-can-eat crab feast.\" Sea otters were once "
    "hunted almost to extinction for their fur.",
    "The library opens at nine.",
]
FILL = [
    "The capital of France is <mask>.",
    "UN Chief Says There Is No <mask> in Syria",
    "My friends are <mask> but they eat too many carbs.",
]
SENTENCES = [
    "UN Chief Says There Is No Military Solution in Syria",
    "The house is wonderful, and we would like to buy it next year.",
    "Where is the nearest train station?",
]
FRENCH = [
    "Le conseil municipal a décidé mardi de fermer le vieux pont du port aux voitures à partir du printemps "
    "prochain, après que des ingénieurs ont découvert des fissures dans deux de ses piliers en acier. Les bus, les "
    "cyclistes et les piétons pourront encore traverser pendant les travaux, qui dureront au moins dix-huit mois et "
    "coûteront environ 42 millions d'euros.",
    "La bibliothèque ouvre à neuf heures.",
]
TOKENIZER_CASES = [
    "Hello  world",
    " lead\n\nnl\ttab trail ",
    "you . me , it 's do n't ? !",
    "café ﬁ ① Straße naïve ½",
    "你好 мир \N{SLIGHTLY SMILING FACE} done",
    "a <mask> b<mask>c </s> d",
    "1234567890 $5.00 e-mail@host #tag don't WE'LL",
    "   ",
    "",
]
# text, labels, template, multi_label
ZERO_SHOT = [
    ("one day I will see the world", ["travel", "cooking", "dancing"], None, False),
    ("one day I will see the world", ["travel", "cooking", "dancing", "exploration"], None, True),
    ("Who are you voting for in 2020?", ["politics", "public health", "economics"], "This text is about {}.", False),
    ("The striker scored twice in the final.", ["sports"], None, False),
    # Over 1024 tokens: the text is cut, the hypothesis is not.
    (" ".join(ARTICLES[:2] * 3), ["infrastructure", "animals"], None, False),
]


def tokenizer(path, src):
    try:
        tok = AutoTokenizer.from_pretrained(path, **({"src_lang": src} if src else {}))
    except Exception as e:  # moussaKam/barthez-*: a BPE file under a unigram class
        print(f"AutoTokenizer: {type(e).__name__}; reading tokenizer.json as it is")
        tok = PreTrainedTokenizerFast(tokenizer_file=f"{path}/tokenizer.json", pad_token="<pad>")
    return tok


def real(args):
    path = args.model_dir
    raw = json.loads(Path(path, "config.json").read_text())
    classify = "Classification" in (raw.get("architectures") or [""])[0]
    tok = tokenizer(path, args.src)
    texts = {"tokenizer": [], "src": args.src, "tgt": args.tgt}
    for case in TOKENIZER_CASES:
        row = tok(case).input_ids
        texts["tokenizer"].append([case, row, tok.decode(row, skip_special_tokens=True)])
    out = {}
    if classify:
        model = load(BartForSequenceClassification, path)
        texts["zero_shot"] = []
        pipe = pipeline("zero-shot-classification", model=model, tokenizer=tok, device="cpu")
        t = time.time()
        for text, labels, template, multi in ZERO_SHOT:
            template = template or "This example is {}."
            r = pipe(text, labels, hypothesis_template=template, multi_label=multi)
            scores = [[a, b] for a, b in zip(r["labels"], r["scores"])]
            texts["zero_shot"].append([text, labels, template, multi, scores])
            print(repr(text[:40]), scores)
        print(f"zero-shot: {time.time() - t:.2f} s")
        texts["pairs"] = [[t, tpl and tpl.format(l[0]) or f"This example is {l[0]}."] for t, l, tpl, _ in ZERO_SHOT[:4]]
        enc = tok([tuple(p) for p in texts["pairs"]], return_tensors="pt", padding=True)
        forward = lambda: {"class_logits": model(**enc).logits}  # noqa: E731
    else:
        cls = {"bart": BartForConditionalGeneration, "mbart": MBartForConditionalGeneration}[raw["model_type"]]
        model = load(cls, path)
        print("generation settings:", model.generation_config.to_diff_dict())
        runs = {"own": {}, "greedy": {"num_beams": 1, "early_stopping": False, "max_new_tokens": 40}}
        prompts = ARTICLES
        if raw["model_type"] == "mbart":
            prompts = SENTENCES if args.src or "en_XX" in tok.get_vocab() else FRENCH
            if args.tgt:
                for s in runs.values():
                    s["forced_bos_token_id"] = tok.convert_tokens_to_ids(args.tgt)
        elif raw["architectures"][0] == "BartModel":
            prompts = FILL
        task = (raw.get("task_specific_params") or {}).get("summarization")
        if task and prompts is not FILL:
            runs["summarization"] = task
        elif prompts is SENTENCES:
            runs["never"] = {"early_stopping": "never", "num_beams": 3, "length_penalty": 0.6, "max_new_tokens": 40}
            runs["never"] |= {k: v for k, v in runs["own"].items()}
        texts["prompts"] = prompts
        enc = tok(prompts, return_tensors="pt", padding=True, padding_side="right", return_token_type_ids=False)
        for name, s in runs.items():
            t = time.time()
            rows = [model.generate(row[m.bool()][None], do_sample=False, **s)[0] for row, m in zip(enc.input_ids, enc.attention_mask)]
            print(f"{name}: {sum(len(r) - 1 for r in rows)} tokens, {time.time() - t:.2f} s, one prompt at a time")
            out[f"gen.{name}"] = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=1)
            out[f"len.{name}"] = torch.tensor([len(r) for r in rows])
            texts[name] = [tok.decode(r, skip_special_tokens=True) for r in rows]
            for a, b in zip(prompts, texts[name]):
                print("  ", repr(a[:50]), "->", repr(b))
        # Teacher-force the greedy outputs.
        dec = out["gen.greedy"][:, :24]
        out["dec_ids"] = dec

        def forward():
            r = model(**enc, decoder_input_ids=dec)
            # Padding is masked wherever it could be read, and rounding there can
            # be far worse than on the tokens; leave it out.
            hidden = r.encoder_last_hidden_state * enc.attention_mask[..., None]
            return {"hidden": hidden, "logits": r.logits}

    out["ids"], out["mask"] = enc.input_ids, enc.attention_mask
    single = forward()
    if args.single:
        out |= single
    else:
        # The reference is double precision; how far torch's own float32 pass
        # lands from it says what a float32 implementation can be held to.
        model.double()
        for k, v in forward().items():
            err = ((single[k] - v).abs().max() / v.abs().max()).item()
            out[k], out[f"torch_err.{k}"] = v, torch.tensor([err])
            print(f"{k}: torch float32 vs float64, relative error {err:.2e}")
    out = {k: v.float().contiguous().clone() if v.is_floating_point() else v.to(torch.int32) for k, v in out.items()}
    save_file(out, args.out, metadata={"texts": json.dumps(texts)})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    sub.add_parser("tiny").add_argument("out_dir")
    r = sub.add_parser("real")
    r.add_argument("model_dir")
    r.add_argument("out")
    r.add_argument("--single", action="store_true")
    r.add_argument("--src")
    r.add_argument("--tgt")
    args = p.parse_args()
    with torch.no_grad():
        tiny(args.out_dir) if args.mode == "tiny" else real(args)
    sys.exit(0)
