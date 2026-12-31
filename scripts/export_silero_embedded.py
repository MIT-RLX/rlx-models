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

"""Export Silero VAD's 16 kHz weights to the legacy RLXV blob.

rlx-vad embeds safetensors: use `export_silero_onnx_weights.py` for that.
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import onnx

from export_silero_onnx_weights import branch_tensors

MAGIC = b"RLXV"
VERSION = 1


def export(onnx_path: Path, out_path: Path) -> None:
    tensors = branch_tensors(onnx.load(str(onnx_path)), sixteen_k=True)
    blob = bytearray(MAGIC)
    blob.extend(struct.pack("<I", VERSION))
    for arr in tensors.values():
        blob.extend(arr.tobytes(order="C"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(blob)
    print(f"wrote {out_path} ({len(blob)} bytes, {len(tensors)} tensors)")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("onnx", nargs="?", type=Path, default=Path("/tmp/silero_vad.onnx"))
    p.add_argument("out", nargs="?", type=Path, default=Path("/tmp/silero_vad_16k.rlxv"))
    args = p.parse_args()
    if not args.onnx.is_file():
        raise SystemExit(f"missing ONNX: {args.onnx}")
    export(args.onnx, args.out)


if __name__ == "__main__":
    main()
