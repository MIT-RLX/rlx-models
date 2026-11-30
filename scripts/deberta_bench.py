#!/usr/bin/env python3
"""rlx-deberta vs HF transformers: speed, memory and precision.

Each measurement is its own process, run under `/usr/bin/time` so both sides
are counted the same way: peak RSS everywhere, plus peak `phys_footprint` on
macOS (RSS undercounts compressed pages there).

    python3 -I scripts/deberta_bench.py --bin target/release/examples/bench \
        --python .venv-trocr/bin/python --rlx-devices cpu,metal,mlx,gpu --hf-devices cpu,mps \
        --lens 16,128,512,2048 --formats f32,bf16,f16,f8 --out /tmp/deberta-bench

Writes `report.md` and `results.json` under `--out`. Precision rows need the
`scripts/deberta_reference.py` output for each model, named
`/tmp/<model dir name>.ref.json` (or `--ref-dir`).
"""

import argparse
import json
import os
import platform
import re
import subprocess
import sys

MODELS = ["weights/embed/edgecoder-31m", "weights/embed/edgecoder-multilingual-61m"]
HERE = os.path.dirname(os.path.abspath(__file__))


def timed(cmd, env=None):
    """Run `cmd` under /usr/bin/time; return (last JSON line, peak RSS MB, peak footprint MB)."""
    mac = platform.system() == "Darwin"
    load = os.getloadavg()[0]
    full = ["/usr/bin/time", "-l" if mac else "-v"] + cmd
    p = subprocess.run(full, capture_output=True, text=True, env={**os.environ, **(env or {})})
    if p.returncode != 0:
        tail = "\n".join(p.stderr.strip().splitlines()[-6:])
        return {"error": tail, "load1": load}, None, None
    lines = [l for l in p.stdout.splitlines() if l.startswith("{")]
    row = json.loads(lines[-1]) if lines else {"error": "no JSON line"}
    row["load1"] = load
    if mac:
        rss = re.search(r"(\d+)\s+maximum resident set size", p.stderr)
        fp = re.search(r"(\d+)\s+peak memory footprint", p.stderr)
        rss = int(rss.group(1)) / 2**20 if rss else None
        fp = int(fp.group(1)) / 2**20 if fp else None
    else:
        rss = re.search(r"Maximum resident set size \(kbytes\): (\d+)", p.stderr)
        rss = int(rss.group(1)) / 1024 if rss else None
        fp = None
    return row, rss, fp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True, help="built rlx-deberta `bench` example")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--rlx-devices", default="cpu")
    ap.add_argument("--hf-devices", default="cpu")
    ap.add_argument("--lens", default="16,128,512,2048")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--formats", default="f32,bf16,f16,f8")
    ap.add_argument("--ref-dir", default="/tmp")
    ap.add_argument("--out", default="/tmp/deberta-bench")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    split = lambda s: [x for x in s.split(",") if x]
    lens = [int(x) for x in split(args.lens)]

    speed, prec = [], []
    for model in split(args.models):
        name = os.path.basename(model.rstrip("/"))
        for impl, devices in (("rlx", split(args.rlx_devices)), ("hf", split(args.hf_devices))):
            for dev in devices:
                for n in lens:
                    if impl == "rlx":
                        cmd = [args.bin, "--weights", model, "--device", dev, "--len", str(n),
                               "--iters", str(args.iters)]
                    else:
                        cmd = [args.python, "-I", os.path.join(HERE, "deberta_bench_hf.py"), model,
                               "--device", dev, "--len", str(n), "--iters", str(args.iters)]
                    row, rss, fp = timed(cmd)
                    row.update(model=name, impl=impl, device=dev, len=n, rss_mb=rss, footprint_mb=fp)
                    speed.append(row)
                    print(json.dumps(row), flush=True)
        ref = os.path.join(args.ref_dir, f"{name}.ref.json")
        if not os.path.exists(ref):
            print(f"skip precision for {name}: no {ref}", file=sys.stderr)
            continue
        for dev in split(args.rlx_devices):
            for fmt in split(args.formats):
                env = {} if fmt == "f32" else {"RLX_NUMBER_FORMAT": fmt}
                row, _, _ = timed([args.bin, "--weights", model, "--device", dev, "--ref", ref], env)
                row.update(model=name, device=dev, format=fmt)
                prec.append(row)
                print(json.dumps(row), flush=True)

    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump({"host": platform.platform(), "speed": speed, "precision": prec}, f, indent=1)
    write_report(args, speed, prec, lens)


def fmt(x, spec):
    return "—" if x is None else format(x, spec)


def write_report(args, speed, prec, lens):
    loads = [r["load1"] for r in speed + prec if "load1" in r]
    out = [f"# rlx-deberta bench ({platform.platform()}, {os.cpu_count()} CPUs)", ""]
    if loads:
        out.append(f"1-minute load average during the runs: {min(loads):.1f}–{max(loads):.1f} "
                   "(other jobs were running; speed figures are under contention).")
        out.append("")
    out.append("## Speed and memory (batch 1, f32)")
    out.append("")
    out.append("Median of warm forward passes; `first` = first call (rlx: includes the graph "
               "compile for that 64-token bucket). Memory is the process peak.")
    out.append("")
    out.append("| model | impl | device | tokens | median ms | p10–p90 ms | tok/s | first s | load s | peak RSS MB | peak footprint MB | load |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in speed:
        if "error" in r:
            out.append(f"| {r['model']} | {r['impl']} | {r['device']} | {r['len']} | error: {r['error'].splitlines()[-1][:80]} |||||||")
            continue
        out.append(
            f"| {r['model']} | {r['impl']} | {r['device']} | {r['len']} | {r['median_ms']:.2f} | "
            f"{r['p10_ms']:.2f}–{r['p90_ms']:.2f} | {r['tokens_per_s']:.0f} | {r['first_s']:.2f} | "
            f"{r['load_s']:.2f} | {fmt(r['rss_mb'], '.0f')} | {fmt(r['footprint_mb'], '.0f')} | {r['load1']:.0f} |"
        )
    out.append("")
    out.append("## Precision vs HF f32 (all reference texts, 8–819 tokens)")
    out.append("")
    out.append("| model | device | number format | max abs | mean abs | min token cosine | max token rel. L2 |")
    out.append("|---|---|---|---|---|---|---|")
    for r in prec:
        if "error" in r:
            out.append(f"| {r['model']} | {r['device']} | {r['format']} | error: {r['error'].splitlines()[-1][:80]} ||||")
            continue
        out.append(
            f"| {r['model']} | {r['device']} | {r['format']} | {r['max_abs']:.2e} | {r['mean_abs']:.2e} | "
            f"{r['min_token_cosine']:.6f} | {r['max_token_rel_l2']:.2e} |"
        )
    path = os.path.join(args.out, "report.md")
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
