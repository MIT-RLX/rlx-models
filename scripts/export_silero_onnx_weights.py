#!/usr/bin/env python3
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
# along with this program. If not, see <https://www.gnu.org/licenses/>.

"""Export Silero VAD ONNX branch weights to safetensors for rlx-vad embedding.

The 16 kHz export is `crates/rlx-vad/weights/silero_vad_16k.safetensors`
(`include_bytes!` in Rust); `--8k` gives the 8 kHz network. Tensors are taken
by name: several layers have the same shape. `--reference wav out.txt` also
writes the official model's probability of each frame of a WAV file at the
branch's rate, for `tests/silero_reference.rs`.

Example::

    curl -sL -o /tmp/silero_vad.onnx \\
      https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx
    python3 scripts/export_silero_onnx_weights.py /tmp/silero_vad.onnx \\
      crates/rlx-vad/weights/silero_vad_16k.safetensors \\
      --reference assets/harness/jfk_16k.wav crates/rlx-vad/tests/silero_jfk_16k.txt
"""

from __future__ import annotations

import argparse
import wave
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
from safetensors.numpy import save_file

NAMES = {
    "stft_conv.weight": "stft.forward_basis_buffer",
    **{
        f"conv{i + 1}.{part}": f"encoder.{i}.reparam_conv.{part}"
        for i in range(4)
        for part in ("weight", "bias")
    },
    **{
        f"lstm_cell.{part}": f"decoder.rnn.{part}"
        for part in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")
    },
    "final_conv.weight": "decoder.decoder.2.weight",
    "final_conv.bias": "decoder.decoder.2.bias",
}


def branch_graph(model: onnx.ModelProto, sixteen_k: bool):
    """The `If` is on `sr == 16000`; its attributes come in any order."""
    if_node = next(n for n in model.graph.node if n.op_type == "If")
    wanted = "then_branch" if sixteen_k else "else_branch"
    return next(a.g for a in if_node.attribute if a.name == wanted)


def branch_tensors(model: onnx.ModelProto, sixteen_k: bool) -> dict[str, np.ndarray]:
    prefix = "16k/" if sixteen_k else "8k/"
    held = {t.name: t for t in branch_graph(model, sixteen_k).initializer}
    tensors = {
        name: numpy_helper.to_array(held[prefix + source]).astype(np.float32)
        for name, source in NAMES.items()
    }
    window = 256 if sixteen_k else 128
    if tensors["stft_conv.weight"].shape != (window + 2, 1, window):
        raise ValueError(f"unexpected STFT {tensors['stft_conv.weight'].shape}")
    return tensors


def export(onnx_path: Path, out_path: Path, sixteen_k: bool = True) -> None:
    tensors = branch_tensors(onnx.load(str(onnx_path)), sixteen_k)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_path))
    print(f"wrote {out_path} ({out_path.stat().st_size} bytes, {'16k' if sixteen_k else '8k'})")
    for name, arr in tensors.items():
        print(f"  {name}: {tuple(arr.shape)} {arr.dtype}")


def reference(onnx_path: Path, wav: Path, out: Path, sixteen_k: bool = True) -> None:
    from onnx.reference import ReferenceEvaluator

    rate, frame = (16_000, 512) if sixteen_k else (8_000, 256)
    with wave.open(str(wav)) as f:
        if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (rate, 1, 2):
            raise ValueError(f"{wav} is not {rate} Hz mono 16-bit")
        pcm = np.frombuffer(f.readframes(f.getnframes()), "<i2").astype(np.float32) / 32768
    run = ReferenceEvaluator(onnx.load(str(onnx_path)))
    context = np.zeros(frame // 8, np.float32)
    state = np.zeros((2, 1, 128), np.float32)
    lines = []
    for at in range(0, len(pcm) - frame + 1, frame):
        chunk = pcm[at : at + frame]
        x = np.concatenate([context, chunk])[None]
        prob, state = run.run(None, {"input": x, "state": state, "sr": np.array(rate, np.int64)})
        context = chunk[-len(context) :]
        lines.append(f"{float(prob.ravel()[0]):.6f}\n")
    out.write_text("".join(lines))
    print(f"wrote {out} ({len(lines)} frames)")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "onnx",
        nargs="?",
        type=Path,
        default=Path("/tmp/silero_vad.onnx"),
    )
    p.add_argument(
        "out",
        nargs="?",
        type=Path,
        default=Path("crates/rlx-vad/weights/silero_vad_16k.safetensors"),
    )
    p.add_argument("--8k", dest="eight_k", action="store_true")
    p.add_argument("--reference", nargs=2, type=Path, metavar=("WAV", "OUT"))
    args = p.parse_args()
    if not args.onnx.is_file():
        raise SystemExit(f"missing ONNX: {args.onnx}")
    export(args.onnx, args.out, sixteen_k=not args.eight_k)
    if args.reference:
        reference(args.onnx, *args.reference, sixteen_k=not args.eight_k)


if __name__ == "__main__":
    main()
