#!/usr/bin/env python3
"""Kimi-K3 reference logits from llama.cpp's independent port, for
`crates/rlx-kimi-k3/tests/llama_reference.rs`.

llama.cpp implements Kimi-K3 from Moonshot's modeling code on its own
(`src/models/kimi-k3.cpp`, converter `conversion/kimi_k3.py`): KDA with the
full-rank gate, NoPE MLA with the output gate, LatentMoE with situ, Attention
Residuals. Kimi-K3.1 (`dsa_config`: a DSA lightning indexer on the MLA layers)
is `src/models/kimi-k31.cpp` in newer trees; a synthetic K3.1 checkpoint is
`rlx-kimi-k3 synth --spec '{"dsa_topk": 2}'`. This script

1. takes a checkpoint in Kimi-K3's real layout (`rlx-kimi-k3 synth --out DIR`
   writes one: bf16 matrices, MXFP4 routed experts, sharded safetensors) and
   adds the `quantization_config` the converter keys MXFP4 experts on,
2. converts it with llama.cpp's converter (`--outtype f32`; the experts stay
   MXFP4). Synthetic checkpoints carry no tokenizer, so a placeholder vocab of
   `vocab_size` tokens is written instead — only token ids are used,
3. builds `scripts/kimi_k3_logits.c` against llama.cpp and runs it: prefill
   logits at every prompt position, then greedy decode,
4. writes those as a JSON fixture.

Run llama.cpp on a GPU (`--ngl 99`, the default): its CPU path quantizes
activations to 8 bits before an MXFP4 matmul (`vec_dot_type`), its Metal path
keeps them in float like rlx does.

    target/debug/rlx-kimi-k3 synth --out /tmp/kimi-synth
    PY=/path/to/venv/bin/python   # torch + numpy (the converter's deps)
    $PY scripts/kimi_k3_llama_reference.py --llama-cpp ~/llama.cpp \\
        --model /tmp/kimi-synth --tokens 3,17,40,8,22 --gen 6 \\
        --out crates/rlx-kimi-k3/tests/fixtures/llama_reference.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def convert(llama: Path, model: Path, out: Path) -> None:
    """Run llama.cpp's converter in-process with the vocab replaced."""
    sys.path[:0] = [str(llama), str(llama / "gguf-py")]
    import convert_hf_to_gguf as conv  # noqa: E402  (llama.cpp's)
    from conversion.kimi_k3 import KimiK3Model  # noqa: E402

    def placeholder_vocab(self) -> None:
        n = self.hparams["vocab_size"]
        w = self.gguf_writer
        w.add_tokenizer_model("gpt2")
        w.add_tokenizer_pre("default")
        w.add_token_list([f"<t{i}>" for i in range(n)])
        w.add_token_types([1] * n)
        w.add_token_merges(["<t0> <t1>"])  # llama.cpp requires a non-empty list
        w.add_bos_token_id(self.hparams.get("bos_token_id", 1))
        w.add_eos_token_id(self.hparams.get("eos_token_id", 2))

    KimiK3Model.set_vocab = placeholder_vocab
    sys.argv = ["convert_hf_to_gguf.py", str(model), "--outtype", "f32", "--outfile", str(out)]
    conv.main()


def with_quant_config(src: Path, dst: Path) -> None:
    shutil.copytree(src, dst)
    cfg_path = dst / "config.json"
    cfg = json.loads(cfg_path.read_text())
    q = {"quant_method": "compressed-tensors", "format": "mxfp4-pack-quantized"}
    cfg.setdefault("architectures", ["KimiK3ForConditionalGeneration"])
    cfg["quantization_config"] = q
    cfg.setdefault("text_config", {})["quantization_config"] = q
    cfg_path.write_text(json.dumps(cfg, indent=2))


def build_harness(llama: Path, lib: Path, out: Path) -> None:
    src = Path(__file__).resolve().parent / "kimi_k3_logits.c"
    subprocess.run(
        [
            "cc", "-O2", str(src), "-o", str(out),
            f"-I{llama / 'include'}", f"-I{llama / 'ggml' / 'include'}",
            f"-L{lib}", "-lllama", "-lggml", "-lggml-base",
            f"-Wl,-rpath,{lib}",
        ],
        check=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama-cpp", required=True, type=Path, help="llama.cpp checkout, built")
    ap.add_argument("--model", required=True, type=Path, help="checkpoint dir (Kimi-K3 layout)")
    ap.add_argument("--tokens", required=True, help="prompt token ids, comma-separated")
    ap.add_argument("--gen", type=int, default=6)
    ap.add_argument("--ngl", type=int, default=99, help="llama.cpp GPU layers (0 = CPU)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--keep", type=Path, help="also copy the converted GGUF here")
    ap.add_argument(
        "--llama-lib",
        type=Path,
        help="directory with the built libllama (default LLAMA_CPP/build/bin)",
    )
    args = ap.parse_args()

    prompt = [int(t) for t in args.tokens.split(",") if t.strip()]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        with_quant_config(args.model, tmp / "model")
        gguf_path = tmp / "kimi.gguf"
        convert(args.llama_cpp, tmp / "model", gguf_path)
        exe = tmp / "kimi_k3_logits"
        build_harness(args.llama_cpp, args.llama_lib or args.llama_cpp / "build" / "bin", exe)
        res = subprocess.run(
            [str(exe), str(gguf_path), str(args.ngl), str(args.gen), *map(str, prompt)],
            capture_output=True,
            text=True,
        )
        if args.keep:
            shutil.copy(gguf_path, args.keep)
        if res.returncode != 0:
            sys.exit(f"llama.cpp harness failed ({res.returncode}):\n{res.stderr}")
    ref = json.loads(res.stdout)
    commit = subprocess.run(
        ["git", "-C", str(args.llama_cpp), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    spec_path = args.model / "synth_spec.json"
    arch = json.loads((args.model / "config.json").read_text()).get("architectures", [""])[0]
    graph = "kimi-k31.cpp" if arch == "KimiK31ForConditionalGeneration" else "kimi-k3.cpp"
    fixture = {
        "spec": json.loads(spec_path.read_text()) if spec_path.exists() else None,
        "reference": f"llama.cpp {commit or '?'} (src/models/{graph}), "
        f"{'GPU' if args.ngl else 'CPU'}, f32 weights + MXFP4 experts",
        "prompt": prompt,
        **ref,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(fixture))
    print(f"wrote {args.out}: tokens {ref['tokens']}")


if __name__ == "__main__":
    main()
