#!/usr/bin/env python3
"""References for crates/rlx-text-encoders and crates/rlx-embed, from transformers.

  text_encoders_dump_reference.py fixtures [OUT_DIR]
      Tiny random models of every architecture and head, with their outputs, as
      safetensors (default crates/rlx-text-encoders/tests/fixtures), and tiny
      cross-encoders with a tokenizer (default crates/rlx-embed/tests/fixtures).
  text_encoders_dump_reference.py real CHECKPOINT_DIR...
      Runs local checkpoints on fixed texts and writes the result beside the
      weights as rlx_reference.safetensors.

Needs torch and transformers >= 5.23 (the release that has the GTE model
natively, so no remote code is run). The original GTE code, Alibaba-NLP/new-impl
modeling.py, was read and its rotary scaling is transcribed in new_impl_inv_freq
to check that a `new` config describes the same model as a `gte` one.
"""

import json
import math
import sys
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForMaskedLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)
from transformers import models as M

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "crates/rlx-text-encoders/tests/fixtures"
OUT_RERANK = HERE.parent / "crates/rlx-embed/tests/fixtures"

LONG = (
    "Rivers shape the land slowly. Water carries sand and gravel downstream, cuts new channels "
    "during floods, and leaves wide plains of fertile soil behind when it retreats. "
)
TEXTS = [
    "A man is eating a bowl of pasta.",
    "Der schnelle braune Fuchs springt über den faulen Hund, während 3.5 Millionen Menschen zusehen!",
    LONG * 8,
]
PAIRS = [
    ("what is the capital of France?", "Paris is the capital and largest city of France."),
    ("what is the capital of France?", "The mitochondrion is the powerhouse of the cell."),
]


def new_impl_inv_freq(dim, base, factor, mixed_b=None):
    """NTKScalingRotaryEmbedding of Alibaba-NLP/new-impl (factor > 1)."""
    base = base * (factor if mixed_b is None else 1)
    inv = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
    if mixed_b is None:
        return inv / factor ** (2 / dim)
    a = torch.tensor(factor).log() / (dim / 2) ** mixed_b
    return inv / (a * torch.arange(1, dim // 2 + 1).float() ** mixed_b).exp()


def randomize(model, seed):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            noise = torch.randn(p.shape, generator=g)
            is_norm = "norm" in name.lower() or name.endswith(("_ln.weight", "_ln.bias"))
            if p.dim() == 1:
                p.copy_((1.0 if is_norm and name.endswith("weight") else 0.0) + 0.1 * noise)
            else:
                p.copy_(0.35 * noise)
    return model.eval()


def tiny(name, cls, cfg, seed, extra=None, config_override=None):
    model = randomize(cls(cfg), seed)
    ids = torch.randint(5, cfg.vocab_size, (2, 30), generator=torch.Generator().manual_seed(seed))
    mask = torch.ones_like(ids)
    ids[1, 17:] = cfg.pad_token_id
    mask[1, 17:] = 0
    kw = {"input_ids": ids, "attention_mask": mask}
    if getattr(cfg, "type_vocab_size", 0) > 1:
        kw["token_type_ids"] = (torch.arange(30)[None] >= 9).long().expand(2, -1).clone()
    with torch.no_grad():
        out = model(**kw)
        base = getattr(model, model.base_model_prefix, model)
        hidden = base(**kw).last_hidden_state
    with tempfile.TemporaryDirectory() as d:
        model.save_pretrained(d)
        tensors = load_file(Path(d) / "model.safetensors")
        config = json.loads((Path(d) / "config.json").read_text())
    assert not any(k.startswith("ref.") for k in tensors)
    tensors["ref.hidden_states"] = hidden
    if "logits" in out:
        tensors["ref.logits"] = out.logits
    for k, v in kw.items():
        tensors[f"ref.{k}"] = v
    tensors.update(extra or {})
    meta = {"config": json.dumps(config)}
    if config_override:
        meta["config_alt"] = json.dumps(config_override(config))
    save_file({k: v.contiguous().clone() for k, v in tensors.items()}, OUT / f"{name}.safetensors", meta)
    print(name, (OUT / f"{name}.safetensors").stat().st_size, sorted(tensors)[:3])


def fixtures():
    OUT.mkdir(parents=True, exist_ok=True)
    bert = dict(vocab_size=48, hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=24)

    from transformers.models.mpnet.modeling_mpnet import MPNetEncoder

    buckets = MPNetEncoder.relative_position_bucket(torch.arange(-511, 512))
    mp = lambda **k: M.mpnet.MPNetConfig(**bert, max_position_embeddings=40, **k)
    tiny("mpnet_base", M.mpnet.MPNetModel, mp(), 1, {"ref.buckets": buckets})
    tiny("mpnet_mlm", M.mpnet.MPNetForMaskedLM, mp(), 2)
    tiny("mpnet_cls", M.mpnet.MPNetForSequenceClassification, mp(num_labels=3), 3)

    db = lambda **k: M.distilbert.DistilBertConfig(
        vocab_size=48, dim=16, n_layers=2, n_heads=2, hidden_dim=24, max_position_embeddings=40, **k
    )
    tiny("distilbert_mlm", M.distilbert.DistilBertForMaskedLM, db(), 4)
    tiny("distilbert_cls", M.distilbert.DistilBertForSequenceClassification, db(num_labels=2, activation="relu"), 5)
    tiny("distilbert_tok", M.distilbert.DistilBertForTokenClassification, db(num_labels=3), 6)

    # local_attention 8: a window of 4 either side, so 30 tokens span eight blocks
    mb_base = {**bert, "num_hidden_layers": 4}
    mb = lambda **k: M.modernbert.ModernBertConfig(
        **mb_base, max_position_embeddings=64, local_attention=8, pad_token_id=1,
        bos_token_id=2, cls_token_id=2, eos_token_id=3, sep_token_id=3, **k,
    )
    legacy = lambda c: {
        **{k: v for k, v in c.items() if k not in ("layer_types", "rope_parameters")},
        "global_attn_every_n_layers": 3,
        "global_rope_theta": 160000.0,
        "local_rope_theta": 10000.0,
    }
    tiny("modernbert_mlm", M.modernbert.ModernBertForMaskedLM, mb(), 7, config_override=legacy)
    tiny(
        "modernbert_cls_mean", M.modernbert.ModernBertForSequenceClassification,
        mb(num_labels=1, classifier_pooling="mean", classifier_activation="silu"), 8,
    )
    tiny(
        "modernbert_cls_bias", M.modernbert.ModernBertForSequenceClassification,
        mb(num_labels=2, classifier_pooling="cls", norm_bias=True, attention_bias=True, mlp_bias=True, classifier_bias=True), 9,
    )
    tiny("modernbert_tok", M.modernbert.ModernBertForTokenClassification, mb(num_labels=3), 10)

    factor, dim = 8.0, 8
    linear = factor ** (2 / dim)
    rope = {"rope_type": "linear", "rope_theta": 20000.0 * factor, "factor": linear}
    native = 1.0 / (rope["rope_theta"] ** (torch.arange(0, dim, 2).float() / dim)) / linear
    assert torch.allclose(native, new_impl_inv_freq(dim, 20000.0, factor), rtol=1e-6)
    gt = lambda **k: M.gte.GteConfig(**bert, max_position_embeddings=64, pad_token_id=1, rope_parameters=dict(rope), **k)
    new = lambda c: {
        **{k: v for k, v in c.items() if k != "rope_parameters"},
        "model_type": "new",
        "architectures": [a.replace("Gte", "New") for a in c["architectures"]],
        "position_embedding_type": "rope",
        "layer_norm_type": "layer_norm",
        "pack_qkv": True,
        "rope_theta": 20000,
        "rope_scaling": {"type": "ntk", "factor": factor},
    }
    tiny("gte_base", M.gte.GteModel, gt(type_vocab_size=0), 11, config_override=new)
    tiny("gte_mlm", M.gte.GteForMaskedLM, gt(type_vocab_size=1), 12, config_override=new)
    tiny("gte_cls", M.gte.GteForSequenceClassification, gt(type_vocab_size=2, num_labels=1), 13, config_override=new)
    tiny("gte_tok", M.gte.GteForTokenClassification, gt(type_vocab_size=1, num_labels=1), 14)


def word_tokenizer(cls, sep, pad, pair_sep, pair_type):
    """One token per word: w5 ... w47, below them the special tokens."""
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    special = {cls: 0, pad: 1, sep: 2, "<unk>": 3}
    if pad == "[PAD]":
        special = {pad: 0, "<unk>": 1, cls: 2, sep: 3}
    vocab = special | {f"w{i}": i for i in range(5, 48)}
    t = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    t.add_special_tokens([k for k in special if k != "<unk>"])
    t.post_processor = processors.TemplateProcessing(
        single=f"{cls}:0 $A:0 {sep}:0",
        pair=f"{cls}:0 $A:0 {pair_sep} $B:{pair_type} {sep}:{pair_type}",
        special_tokens=[(k, special[k]) for k in (cls, sep)],
    )
    return t


def rerank_fixtures():
    """Cross-encoders with both kinds of head, scored on word pairs one at a time."""
    OUT_RERANK.mkdir(parents=True, exist_ok=True)
    small = dict(
        vocab_size=48, hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=24,
        max_position_embeddings=64, num_labels=1,
    )
    pairs = [("w5 w6 w7", "w8 w9 w10 w11 w12"), ("w5 w6 w7", "w20"), ("w5 w6 w7", "w30 w31 w32 w33 w34 w35 w36 w37")]
    bert, xlmr = M.bert, M.xlm_roberta
    for name, cls, cfg, tok, seed in [
        (
            "rerank_bert", bert.BertForSequenceClassification,
            bert.BertConfig(**small, type_vocab_size=2, pad_token_id=0),
            word_tokenizer("[CLS]", "[SEP]", "[PAD]", "[SEP]:0", 1), 21,
        ),
        (
            "rerank_xlmr", xlmr.XLMRobertaForSequenceClassification,
            xlmr.XLMRobertaConfig(**small, type_vocab_size=1, pad_token_id=1, layer_norm_eps=1e-5),
            word_tokenizer("<s>", "</s>", "<pad>", "</s>:0 </s>:0", 0), 22,
        ),
    ]:
        model = randomize(cls(cfg), seed)
        scores = []
        for a, b in pairs:
            e = tok.encode(a, b)
            with torch.no_grad():
                out = model(input_ids=torch.tensor([e.ids]), token_type_ids=torch.tensor([e.type_ids]))
            scores.append(out.logits[0, 0])
        with tempfile.TemporaryDirectory() as d:
            model.save_pretrained(d)
            tensors = load_file(Path(d) / "model.safetensors")
            config = (Path(d) / "config.json").read_text()
        tensors["ref.scores"] = torch.stack(scores)
        meta = {"config": config, "tokenizer": tok.to_str(), "pairs": json.dumps(pairs)}
        save_file({k: v.contiguous().clone() for k, v in tensors.items()}, OUT_RERANK / f"{name}.safetensors", meta)
        print(name, scores)


def pooled(d, hidden, mask):
    """The embedding by 1_Pooling/config.json and modules.json."""
    cfg = json.loads((d / "1_Pooling/config.json").read_text())
    if cfg["pooling_mode_cls_token"]:
        e = hidden[:, 0]
    else:
        assert cfg["pooling_mode_mean_tokens"]
        m = mask[..., None].float()
        e = (hidden * m).sum(1) / m.sum(1)
    if "Normalize" in (d / "modules.json").read_text():
        e = torch.nn.functional.normalize(e, dim=-1)
    return e


def real(d):
    d = Path(d)
    cfg = AutoConfig.from_pretrained(d)
    tok = AutoTokenizer.from_pretrained(d)
    arch = (cfg.architectures or [""])[0]
    with safe_open(d / "model.safetensors", "pt") as f:
        keys = set(f.keys())
    limit = 512
    if (d / "sentence_bert_config.json").exists():
        limit = min(limit, json.loads((d / "sentence_bert_config.json").read_text())["max_seq_length"])
    out, meta = {}, {"texts": json.dumps(TEXTS), "max_length": str(limit), "torch": torch.__version__}
    x = tok(TEXTS, padding=True, truncation=True, max_length=limit, return_tensors="pt")
    kw = {"input_ids": x["input_ids"], "attention_mask": x["attention_mask"]}
    model = AutoModel.from_pretrained(d, dtype=torch.float32).eval()
    with torch.no_grad():
        hidden = model(**kw).last_hidden_state
    out |= {"input_ids": kw["input_ids"], "attention_mask": kw["attention_mask"], "hidden_states": hidden}
    if (d / "1_Pooling/config.json").exists():
        out["embeddings"] = pooled(d, hidden, kw["attention_mask"])
    del model
    if arch.endswith("ForSequenceClassification"):
        model = AutoModelForSequenceClassification.from_pretrained(d, dtype=torch.float32).eval()
        with torch.no_grad():
            out["logits"] = model(**kw).logits
            p = tok([q for q, _ in PAIRS], [t for _, t in PAIRS], padding=True, truncation=True, max_length=limit, return_tensors="pt")
            out["pair_logits"] = model(**p).logits
        meta["pairs"] = json.dumps(PAIRS)
    elif arch.endswith("ForMaskedLM") and any("lm_head" in k or "vocab_" in k or k == "decoder.bias" for k in keys):
        model = AutoModelForMaskedLM.from_pretrained(d, dtype=torch.float32).eval()
        text = f"The capital of France is {tok.mask_token}."
        m = tok(text, return_tensors="pt")
        with torch.no_grad():
            logits = model(**m).logits
        at = int((m["input_ids"][0] == tok.mask_token_id).nonzero()[0])
        out |= {"mlm_input_ids": m["input_ids"], "mlm_logits": logits}
        meta |= {"mlm_text": text, "mlm_top": tok.decode([int(logits[0, at].argmax())]).strip()}
        print("  fill-mask:", meta["mlm_top"])
    save_file({k: v.contiguous().clone() for k, v in out.items()}, d / "rlx_reference.safetensors", meta)
    print(d.name, arch, {k: list(v.shape) for k, v in out.items()})


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "fixtures":
        if len(sys.argv) > 2:
            OUT = OUT_RERANK = Path(sys.argv[2])
        fixtures()
        rerank_fixtures()
    elif len(sys.argv) > 2 and sys.argv[1] == "real":
        for a in sys.argv[2:]:
            real(a)
    else:
        sys.exit(__doc__)
