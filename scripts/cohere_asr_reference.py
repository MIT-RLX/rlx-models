#!/usr/bin/env python3
"""Reference tensors for `crates/rlx-cohere-asr` from transformers' `cohere_asr_v2`.

Usage:
    .venv-cohere-asr/bin/python scripts/cohere_asr_reference.py \
        --model weights/asr/cohere-transcribe-2.0-nano \
        --out .cache/cohere-asr-ref/cohere-transcribe-2.0-nano \
        [--language en] [--mode verbatim] WAV [WAV ...]

Needs transformers from main (the model is not in a release yet), torch,
soundfile, safetensors. Runs in float32 with the feature extractor's dither
off (rlx does not dither). Per WAV it writes `<stem>.safetensors`:

    input_features [F, n_mels], attention_mask [F]
    encoder_hidden [T, d_enc]           encoder output after its final norm
    timestamp_hidden / boundary_hidden  [T, d_enc] blocks the alignment heads read
    sequence [L] (int64)                greedy `generate`, prompt included
    logits [L - 1, vocab]               teacher-forced logits over `sequence[:-1]`
    word_timestamp_logits [T, ctc_vocab], word_boundary_logits [F, 2]

and `<stem>.json` with the transcript and prompt.
"""

import argparse
import json
import pathlib

import numpy as np
import soundfile as sf
import torch
from safetensors.torch import save_file
from transformers import AutoProcessor, CohereAsrV2ForConditionalGeneration


def load_wav(path):
    pcm, sr = sf.read(path, dtype="float32", always_2d=True)
    pcm = pcm.mean(axis=1)
    if sr != 16000:
        raise SystemExit(f"{path}: {sr} Hz, the reference wants 16 kHz audio")
    return pcm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--language", default=None)
    ap.add_argument("--mode", default="verbatim")
    ap.add_argument("wavs", nargs="+")
    args = ap.parse_args()

    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    processor = AutoProcessor.from_pretrained(args.model)
    processor.feature_extractor.dither = 0.0
    model = CohereAsrV2ForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    head = model.config.alignment_head_config
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for wav in args.wavs:
        pcm = load_wav(wav)
        inputs = processor.apply_transcription_request(
            pcm, language=args.language, transcript_mode=args.mode
        )
        if len(inputs["audio_chunk_index"]) != 1:
            raise SystemExit(f"{wav}: longer than one chunk; use a clip under 30 s")
        feats = inputs["input_features"].to(torch.float32)
        mask = inputs["attention_mask"]
        with torch.inference_mode():
            enc = model.model.encoder(feats, attention_mask=mask, output_hidden_states=True)
            enc_frames = int(enc.attention_mask[0].sum())
            seq = model.generate(
                input_features=feats,
                attention_mask=mask,
                decoder_input_ids=inputs["decoder_input_ids"],
                do_sample=False,
                num_beams=1,
            )[0]
            tf = model(
                input_features=feats,
                attention_mask=mask,
                decoder_input_ids=seq[None, :-1],
            )
            align = model.get_alignment_logits(enc, feats, mask)
        valid = int(mask[0].sum())
        tensors = {
            "input_features": feats[0],
            "attention_mask": mask[0].to(torch.float32),
            "encoder_hidden": enc.last_hidden_state[0, :enc_frames],
            "timestamp_hidden": enc.hidden_states[head.word_timestamp_layer + 1][0, :enc_frames],
            "boundary_hidden": enc.hidden_states[head.word_boundary_layer + 1][0, :enc_frames],
            "sequence": seq.to(torch.int64),
            "logits": tf.logits[0],
            "word_timestamp_logits": align.word_timestamp_logits[0, :enc_frames],
            "word_boundary_logits": align.word_boundary_logits[0],
        }
        stem = pathlib.Path(wav).stem
        save_file({k: v.contiguous() for k, v in tensors.items()}, str(out / f"{stem}.safetensors"))
        text = processor.decode(seq, skip_special_tokens=True)
        meta = {
            "wav": str(pathlib.Path(wav).resolve()),
            "language": args.language,
            "mode": args.mode,
            "samples": int(len(pcm)),
            "valid_frames": valid,
            "encoder_frames": enc_frames,
            "prompt_ids": inputs["decoder_input_ids"][0].tolist(),
            "sequence": seq.tolist(),
            "transcript": text,
        }
        (out / f"{stem}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
        print(f"{stem}: {enc_frames} encoder frames, {len(seq)} tokens: {text}")


if __name__ == "__main__":
    main()
