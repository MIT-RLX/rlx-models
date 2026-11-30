#!/usr/bin/env python3
"""Tiny random DeBERTa checkpoints, one per variant, with HF outputs to match.

    .venv-trocr/bin/python -I scripts/deberta_variants_reference.py /tmp/deberta-variants

Each variant is a `transformers` model built from a small config with random
weights, saved under `<out>/<name>/` (`config.json` + `model.safetensors`),
with `<out>/<name>/reference.json`: a padded batch of two sequences
(`input_ids`, `attention_mask`, `token_type_ids`) and the model's f32 output
for it (`last_hidden_state`, or `logits` for a head). The Rust side
(`crates/rlx-deberta/tests/variants_live.rs`) loads each and compares.

The variants cover what the real EdgeCoder checkpoints do not: DeBERTa v1
(`model_type: deberta`, fused `in_proj` with `q_bias` / `v_bias`, talking
heads), the conv layer (plain and grouped), every activation rlx maps, absolute positions and token types, no
relative attention, separate position projections, and the sequence- and
token-classification heads.
"""

import json
import os
import sys

import torch
from transformers import (
    DebertaConfig,
    DebertaForMaskedLM,
    DebertaForQuestionAnswering,
    DebertaForSequenceClassification,
    DebertaForTokenClassification,
    DebertaModel,
    DebertaV2Config,
    DebertaV2ForMaskedLM,
    DebertaV2ForMultipleChoice,
    DebertaV2ForQuestionAnswering,
    DebertaV2ForSequenceClassification,
    DebertaV2ForTokenClassification,
    DebertaV2Model,
)

V2 = dict(
    vocab_size=120,
    hidden_size=32,
    num_hidden_layers=2,
    num_attention_heads=4,
    intermediate_size=48,
    max_position_embeddings=64,
    layer_norm_eps=1e-7,
    hidden_dropout_prob=0.0,
    attention_probs_dropout_prob=0.0,
    relative_attention=True,
    position_buckets=8,
    max_relative_positions=32,
    pos_att_type=["p2c", "c2p"],
    share_att_key=True,
    norm_rel_ebd="layer_norm",
    position_biased_input=False,
    type_vocab_size=0,
    pad_token_id=0,
)

V1 = dict(
    vocab_size=120,
    hidden_size=32,
    num_hidden_layers=2,
    num_attention_heads=4,
    intermediate_size=48,
    max_position_embeddings=64,
    layer_norm_eps=1e-7,
    hidden_dropout_prob=0.0,
    attention_probs_dropout_prob=0.0,
    relative_attention=True,
    max_relative_positions=-1,
    pos_att_type="c2p|p2c",
    position_biased_input=False,
    type_vocab_size=0,
    pad_token_id=0,
)


def variants():
    yield "v2-base", DebertaV2Model, DebertaV2Config(**V2)
    yield "v2-separate-proj-relu", DebertaV2Model, DebertaV2Config(
        **{**V2, "share_att_key": False, "hidden_act": "relu", "norm_rel_ebd": "none"}
    )
    yield "v2-conv-gelu-new", DebertaV2Model, DebertaV2Config(
        **{**V2, "conv_kernel_size": 3, "conv_act": "gelu", "hidden_act": "gelu_new", "embedding_size": 24}
    )
    yield "v2-conv-tanh-silu", DebertaV2Model, DebertaV2Config(
        **{**V2, "conv_kernel_size": 3, "hidden_act": "silu"}
    )
    yield "v2-grouped-conv", DebertaV2Model, DebertaV2Config(
        **{**V2, "conv_kernel_size": 5, "conv_groups": 4, "conv_act": "gelu"}
    )
    yield "v2-absolute-types-quick-gelu", DebertaV2Model, DebertaV2Config(
        **{**V2, "position_biased_input": True, "type_vocab_size": 2, "hidden_act": "quick_gelu"}
    )
    yield "v2-no-relative", DebertaV2Model, DebertaV2Config(
        **{**V2, "relative_attention": False, "position_biased_input": True}
    )
    yield "v2-c2p-only-unbucketed", DebertaV2Model, DebertaV2Config(
        **{**V2, "pos_att_type": ["c2p"], "position_buckets": -1, "max_relative_positions": 12}
    )
    yield "v2-seq-cls", DebertaV2ForSequenceClassification, DebertaV2Config(
        **{**V2, "num_labels": 3, "pooler_hidden_size": 32, "pooler_hidden_act": "gelu", "pooler_dropout": 0.0}
    )
    yield "v2-token-cls", DebertaV2ForTokenClassification, DebertaV2Config(**{**V2, "num_labels": 5})
    yield "v2-qa", DebertaV2ForQuestionAnswering, DebertaV2Config(**{**V2, "num_labels": 2})
    yield "v2-multiple-choice", DebertaV2ForMultipleChoice, DebertaV2Config(
        **{**V2, "pooler_hidden_size": 32, "pooler_hidden_act": "tanh", "pooler_dropout": 0.0}
    )
    yield "v2-mlm-legacy-factorized", DebertaV2ForMaskedLM, DebertaV2Config(
        **{**V2, "legacy": True, "embedding_size": 24}
    )
    yield "v2-mlm", DebertaV2ForMaskedLM, DebertaV2Config(**{**V2, "legacy": False, "hidden_act": "gelu_new"})
    yield "v1-base", DebertaModel, DebertaConfig(**V1)
    yield "v1-absolute-types-tanh", DebertaModel, DebertaConfig(
        **{**V1, "position_biased_input": True, "type_vocab_size": 2, "hidden_act": "tanh", "max_relative_positions": 20}
    )
    yield "v1-talking-head", DebertaModel, DebertaConfig(**{**V1, "talking_head": True})
    yield "v1-talking-head-seq-cls", DebertaForSequenceClassification, DebertaConfig(
        **{**V1, "talking_head": True, "position_biased_input": True, "num_labels": 3, "pooler_dropout": 0.0}
    )
    yield "v1-seq-cls", DebertaForSequenceClassification, DebertaConfig(
        **{**V1, "num_labels": 2, "pooler_hidden_size": 32, "pooler_hidden_act": "tanh", "pooler_dropout": 0.0}
    )
    yield "v1-token-cls-gelu-new", DebertaForTokenClassification, DebertaConfig(
        **{**V1, "num_labels": 4, "hidden_act": "gelu_new"}
    )
    yield "v1-qa", DebertaForQuestionAnswering, DebertaConfig(**{**V1, "num_labels": 2})
    yield "v1-mlm", DebertaForMaskedLM, DebertaConfig(**{**V1, "legacy": False})
    yield "v1-mlm-legacy", DebertaForMaskedLM, DebertaConfig(**{**V1, "legacy": True})


def head_of(cls):
    n = cls.__name__
    for suffix, head in [
        ("ForSequenceClassification", "SequenceClassification"),
        ("ForTokenClassification", "TokenClassification"),
        ("ForQuestionAnswering", "QuestionAnswering"),
        ("ForMultipleChoice", "MultipleChoice"),
        ("ForMaskedLM", "MaskedLm"),
    ]:
        if n.endswith(suffix):
            return head
    return "None"


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/deberta-variants"
    os.makedirs(out, exist_ok=True)
    # Two sequences: 23 and 15 real tokens, the second padded. 23 > 2 · 8
    # buckets reaches the log buckets; > 12 reaches the unbucketed clamp.
    g = torch.Generator().manual_seed(7)
    lens = [23, 15]
    seq = max(lens)
    ids = torch.randint(3, 120, (2, seq), generator=g)
    mask = torch.zeros(2, seq, dtype=torch.long)
    for r, n in enumerate(lens):
        mask[r, :n] = 1
        ids[r, n:] = 0
    types = torch.randint(0, 2, (2, seq), generator=g) * mask
    names = []
    for i, (name, cls, cfg) in enumerate(variants()):
        torch.manual_seed(100 + i)
        model = cls(cfg).eval()
        # Non-trivial biases and norms, so a dropped bias or a wrong norm shows;
        # head weights well above the 0.02 init, so the logits are not just
        # the classifier's bias.
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n.endswith("bias") or "LayerNorm" in n or n.endswith("_bias"):
                    p.add_(torch.randn(p.shape, generator=g) * 0.2)
                if n.startswith(("pooler.", "classifier.", "qa_outputs.")) and n.endswith("weight"):
                    p.mul_(20.0)
                # Talking heads at the 0.02 init flatten every score to ~0, so
                # the softmax is uniform whatever the mixing: start near the
                # identity instead.
                if "head_logits_proj" in n or "head_weights_proj" in n:
                    p.copy_(torch.eye(p.shape[0]) + 0.5 * torch.randn(p.shape, generator=g))
        d = os.path.join(out, name)
        model.save_pretrained(d, safe_serialization=True)
        head = head_of(cls)
        b_ids, b_mask, b_types = ids, mask, types
        if head == "MultipleChoice":
            # Two questions of three choices each: the six sequences are
            # the batch's two rows, three times over, with a different
            # first token per choice.
            b_ids = ids.repeat_interleave(3, 0).clone()
            b_ids[:, 1] = torch.arange(6) + 10
            b_mask = mask.repeat_interleave(3, 0)
            b_types = types.repeat_interleave(3, 0)
        kwargs = dict(input_ids=b_ids, attention_mask=b_mask)
        if head == "MultipleChoice":
            kwargs = {k: v.view(2, 3, -1) for k, v in kwargs.items()}
        if cfg.type_vocab_size > 0:
            kwargs["token_type_ids"] = b_types.view(2, 3, -1) if head == "MultipleChoice" else b_types
        with torch.no_grad():
            o = model(**kwargs)
        if head == "QuestionAnswering":
            y = torch.stack([o.start_logits, o.end_logits], -1)
        elif hasattr(o, "logits"):
            y = o.logits
        else:
            y = o.last_hidden_state
        ref = {
            "head": head,
            "input_ids": b_ids.tolist(),
            "attention_mask": b_mask.tolist(),
            "token_type_ids": b_types.tolist() if cfg.type_vocab_size > 0 else None,
            "choices": 3 if head == "MultipleChoice" else None,
            "values": y.float().flatten().tolist(),
            "shape": list(y.shape),
        }
        with open(os.path.join(d, "reference.json"), "w") as f:
            json.dump(ref, f)
        names.append(name)
        print(f"{name}: {cls.__name__} {head} {list(y.shape)}")
    with open(os.path.join(out, "variants.json"), "w") as f:
        json.dump(names, f)


if __name__ == "__main__":
    main()
