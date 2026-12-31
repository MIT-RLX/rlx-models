#!/usr/bin/env python3
"""transformers references for crates/rlx-t5.

  t5_dump_reference.py tiny OUT_DIR
      One randomly initialised model per variant with its outputs, as
      OUT_DIR/<variant>.safetensors (crates/rlx-t5/tests/fixtures). Weights are
      stored under "w.<name>", references under other names, config.json in the
      metadata.
  t5_dump_reference.py real MODEL_DIR OUT.safetensors [PROMPT ...]
      References from a real checkpoint for tests/real_parity.rs.

Needs torch and transformers (written against 5.27), and protobuf for a
checkpoint that only has spiece.model.
"""

import json
import sys
import tempfile
import time
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer
from transformers import MT5ForConditionalGeneration, T5ForConditionalGeneration, UMT5ForConditionalGeneration
from transformers.models.t5.modeling_t5 import T5Attention

CLASSES = {
    "t5": T5ForConditionalGeneration,
    "mt5": MT5ForConditionalGeneration,
    "umt5": UMT5ForConditionalGeneration,
}

BASE = {
    "vocab_size": 64,
    "d_model": 16,
    "d_kv": 6,  # 3 heads of 6 = 18, not d_model
    "num_heads": 3,
    "d_ff": 24,
    # generate() sizes its cache by num_layers, so the decoder cannot be deeper.
    "num_layers": 3,
    "num_decoder_layers": 2,
    "relative_attention_num_buckets": 32,
    "relative_attention_max_distance": 128,
    "layer_norm_epsilon": 1e-6,
    "is_encoder_decoder": True,
    "pad_token_id": 0,
    "eos_token_id": 1,
    "decoder_start_token_id": 0,
}

VARIANTS = {
    "t5": {"model_type": "t5", "feed_forward_proj": "relu"},
    "t5_v1_1": {"model_type": "t5", "feed_forward_proj": "gated-gelu", "tie_word_embeddings": False},
    # MT5ForConditionalGeneration never scales its output, not even with this.
    "mt5": {"model_type": "mt5", "feed_forward_proj": "gated-gelu", "tie_word_embeddings": True},
    "umt5": {"model_type": "umt5", "feed_forward_proj": "gated-gelu", "tie_word_embeddings": False},
}

# name -> generate() arguments; the Rust test spells out the same table.
SETTINGS = {
    "greedy": {"num_beams": 1},
    "beam4": {"num_beams": 4},
    "beam3_full": {
        "num_beams": 3,
        "length_penalty": 2.0,
        "early_stopping": True,
        "no_repeat_ngram_size": 2,
        "min_length": 5,
    },
    "beam2_never": {"num_beams": 2, "early_stopping": "never", "length_penalty": 0.5},
}


def load(path):
    raw = json.loads(Path(path, "config.json").read_text())
    # google/umt5-* have no model_type.
    kind = raw.get("model_type") or raw["architectures"][0].split("For")[0].lower()
    model, info = CLASSES[kind].from_pretrained(path, dtype=torch.float32, output_loading_info=True)
    assert not info["missing_keys"], info["missing_keys"]
    return model.eval()


def generate(model, ids, mask, new_tokens, settings):
    return model.generate(
        input_ids=ids, attention_mask=mask, max_new_tokens=new_tokens, do_sample=False, **settings
    )


def tiny_model(variant, seed):
    torch.manual_seed(seed)
    config = BASE | VARIANTS[variant]
    cls = CLASSES[config["model_type"]]
    kwargs = {k: v for k, v in config.items() if k != "model_type"}
    model = cls(cls.config_class(**kwargs))
    state = {k: v.detach().clone().contiguous() for k, v in model.state_dict().items()}
    # Copies some published checkpoints carry.
    if variant != "t5":
        state["lm_head.weight"] = torch.randn_like(state["shared.weight"]) * 0.6
    else:
        for k in ["lm_head.weight", "encoder.embed_tokens.weight", "decoder.embed_tokens.weight"]:
            state.pop(k, None)
        state["decoder.block.0.layer.1.EncDecAttention.relative_attention_bias.weight"] = torch.randn(32, 3)
    # The default init barely attends; make position and content matter.
    for k in state:
        if "relative_attention_bias" in k:
            state[k] = state[k] * 4
        elif ".q.weight" in k:
            state[k] = state[k] * 6
        elif variant == "t5" and k.startswith("decoder.") and (".o.weight" in k or ".wo.weight" in k):
            # A tied head otherwise just echoes the input token.
            state[k] = state[k] * 4
    # Go through from_pretrained, so transformers' own loading rules apply.
    with tempfile.TemporaryDirectory() as d:
        save_file(state, f"{d}/model.safetensors", metadata={"format": "pt"})
        Path(d, "config.json").write_text(json.dumps(config))
        model = load(d)
    if variant != "t5":
        assert not torch.equal(model.lm_head.weight, model.shared.weight)
    return config, state, model


def tiny_outputs(model):
    g = torch.Generator().manual_seed(7)
    out = {}
    lens = [9, 4, 7]
    ids = torch.zeros(3, 9, dtype=torch.long)
    mask = torch.zeros(3, 9, dtype=torch.long)
    for i, n in enumerate(lens):
        ids[i, :n] = torch.randint(2, 64, (n,), generator=g)
        ids[i, n - 1] = 1
        mask[i, :n] = 1
    out["ids"], out["mask"] = ids, mask
    for name, s in SETTINGS.items():
        out[f"gen.{name}"] = generate(model, ids, mask, 12, s)
    # In double precision, so the reference adds no rounding of its own.
    model = model.double()
    out["hidden"] = model.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
    out["hidden_nomask"] = model.encoder(input_ids=ids).last_hidden_state
    # Left padding.
    lids, lmask = ids.clone(), mask.clone()
    for i, n in enumerate(lens):
        lids[i], lmask[i] = lids[i].roll(9 - n), lmask[i].roll(9 - n)
    out["left_ids"], out["left_mask"] = lids, lmask
    out["left_hidden"] = model.encoder(input_ids=lids, attention_mask=lmask).last_hidden_state
    # Longer than relative_attention_max_distance.
    long = torch.randint(2, 64, (1, 150), generator=g)
    out["long_ids"] = long
    out["long_hidden"] = model.encoder(input_ids=long).last_hidden_state
    dec = torch.randint(1, 64, (3, 40), generator=g)
    dec[:, 0] = 0
    out["dec_ids"] = dec
    out["logits"] = model(input_ids=ids, attention_mask=mask, decoder_input_ids=dec).logits
    return {k: v.float() if v.is_floating_point() else v for k, v in out.items()}


def tiny(out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    for i, variant in enumerate(VARIANTS):
        # A random model rarely ends a sequence; take the first seed where the
        # searches both stop early and run to the limit.
        for seed in range(100 * i, 100 * i + 100):
            config, state, model = tiny_model(variant, seed)
            with torch.no_grad():
                out = tiny_outputs(model)
            gen = [out[f"gen.{n}"] for n in SETTINGS]
            ended = [(g[:, 1:] == 1).any(1) for g in gen]
            distinct = min(len(set(g.flatten().tolist())) for g in gen) >= 8
            if distinct and any(e.any() for e in ended[1:]) and any((~e).any() for e in ended[1:]):
                break
        else:
            raise SystemExit(f"{variant}: no suitable seed")
        if variant == "t5":
            rel = torch.arange(-1500, 1501)
            for name, bi in [("buckets_bi", True), ("buckets_causal", False)]:
                out[name] = T5Attention._relative_position_bucket(rel, bi, 32, 128)
        tensors = {f"w.{k}": v for k, v in state.items()}
        for k, v in out.items():
            tensors[k] = v.to(torch.int32) if not v.is_floating_point() else v.contiguous().clone()
        path = out_dir / f"{variant}.safetensors"
        save_file(tensors, path, metadata={"config": json.dumps(config)})
        print(f"{path}: seed {seed}, {path.stat().st_size} bytes")
        for n in SETTINGS:
            print("  ", n, out[f"gen.{n}"].tolist())


PROMPTS = [
    "translate English to German: The house is wonderful.",
    "translate English to French: I would like to know where the nearest train station is, please.",
    "summarize: studies have shown that owning a dog is good for you. Dog owners walk more, sleep better and "
    "report lower levels of stress than people who do not have a pet at home.",
    "Answer the following question. What is the capital of Italy?",
    "cola sentence: The course is jumping well.",
    "The <extra_id_0> walks in <extra_id_1> park",
]


TOKENIZER_CASES = [
    "Hello  world",
    " lead\n\nnl\ttab trail ",
    "you . me , it 's do n't ? !",
    "café ﬁ ① Straße naïve ½",
    "你好 мир \N{SLIGHTLY SMILING FACE} done",
    "a <extra_id_0> b<extra_id_1>c  <extra_id_12>",
    "",
]


def real(model_dir, out_path, prompts):
    prompts = prompts or PROMPTS
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = load(model_dir)
    enc = tok(prompts, return_tensors="pt", padding=True, padding_side="right")
    ids, mask = enc.input_ids, enc.attention_mask
    out = {"ids": ids, "mask": mask}
    texts = {"prompts": prompts, "tokenizer": []}
    for case in TOKENIZER_CASES:
        row = tok(case).input_ids
        texts["tokenizer"].append([case, row, tok.decode(row, skip_special_tokens=True)])
    with torch.no_grad():
        for name, s in SETTINGS.items():
            if name not in ("greedy", "beam4", "beam3_full"):
                continue
            t = time.time()
            rows = [
                generate(model, ids[i : i + 1, : int(mask[i].sum())], None, 48, s)[0] for i in range(len(prompts))
            ]
            print(f"{name}: {sum(len(r) - 1 for r in rows)} tokens, {time.time() - t:.2f} s, one prompt at a time")
            out[f"gen.{name}"] = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=0)
            out[f"len.{name}"] = torch.tensor([len(r) for r in rows])
            texts[name] = [tok.decode(r, skip_special_tokens=True) for r in rows]
            for p, t in zip(prompts, texts[name]):
                print("  ", repr(p[:50]), "->", repr(t))
        # Teacher-force the greedy outputs.
        dec = out["gen.greedy"][:, :24]
        out["dec_ids"] = dec

        def forward():
            r = model(input_ids=ids, attention_mask=mask, decoder_input_ids=dec)
            return {"hidden": r.encoder_last_hidden_state, "logits": r.logits}

        # The reference is double precision; how far torch's own float32 pass
        # lands from it says what a float32 implementation can be held to.
        single = forward()
        model = model.double()
        for k, v in forward().items():
            out[k] = v
            err = ((single[k] - v).abs().max() / v.abs().max()).item()
            out[f"torch_err.{k}"] = torch.tensor([err])
            print(f"{k}: torch float32 vs float64, relative error {err:.2e}")
    out = {k: v.float().contiguous() if v.is_floating_point() else v.to(torch.int32) for k, v in out.items()}
    save_file(out, out_path, metadata={"texts": json.dumps(texts)})


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "tiny":
        tiny(sys.argv[2])
    elif len(sys.argv) >= 4 and sys.argv[1] == "real":
        real(sys.argv[2], sys.argv[3], sys.argv[4:])
    else:
        raise SystemExit(__doc__)
