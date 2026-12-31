"""Marlin-4B-Dory's published benchmark setup, as far as it can be recovered.

    python -I scripts/marlin_eval.py make math500 --out q.jsonl [--n 100 --seed 2]
    batch --weights weights/lm/marlin-4b-dory --input q.jsonl --device metal > a.jsonl
    python -I scripts/marlin_eval.py report math500 a.jsonl

(`batch` is the rlx-marlin example of that name.) The authors publish results
but no evaluation code, so the prompts here are inferred: slot budgets from
`mean slots = unclosed * budget / n`, answer formats from the published answer
lengths, and no system prompt because that reproduces how often the model
closes its reasoning block at once on IFEval. The MATH and HumanEval prompts
fit the published statistics; the MBPP and GSM8K wordings are guesses. `report` prints the run beside
the published numbers. Questions come from the Hugging Face dataset server;
only math500 and gsm8k are scored (plain string match after normalizing).
"""

import argparse
import json
import random
import re
import urllib.request

FENCE = "```"
# dataset, config, split, rows, budget, prompt, published (score, slots, closed by itself, answer tokens)
TASKS = {
    "math500": ("HuggingFaceH4/MATH-500", "default", "test", 500, 512,
                lambda r: r["problem"] + "\n\nPut your final answer within \\boxed{}.", (70.0, 423.3, 0.424, 8.6)),
    "gsm8k": ("openai/gsm8k", "main", "test", 1319, 256,
              lambda r: r["question"] + "\n\nGive the final answer as '#### <number>'.", (87.19, 231.0, 0.3017, 4.3)),
    "humaneval": ("openai/openai_humaneval", "openai_humaneval", "test", 164, 384,
                  lambda r: r["prompt"], (88.41, 295.0, 0.2317, 193.3)),
    "mbpp": ("google-research-datasets/mbpp", "sanitized", "test", 257, 384,
             lambda r: f"{r['prompt']}\n\nTests:\n" + "\n".join(r["test_list"])
             + f"\n\nOutput only the Python function in a {FENCE}python block, with no explanation.", (73.54, 58.3, 0.8482, 51.9)),
    "ifeval": ("google/IFEval", "default", "train", 541, 256, lambda r: r["prompt"], (71.16, 5.7, 0.9778, 279.8)),
}


def rows(task):
    name, config, split, count = TASKS[task][:4]
    out = []
    while len(out) < count:
        url = ("https://datasets-server.huggingface.co/rows?dataset=" + urllib.request.quote(name, safe="")
               + f"&config={config}&split={split}&offset={len(out)}&length=100")
        with urllib.request.urlopen(url) as f:
            page = [r["row"] for r in json.load(f)["rows"]]
        if not page:
            raise SystemExit(f"{name}: got {len(out)} of {count} rows")
        out += page
    return out


def boxed(text):
    at = text.rfind("\\boxed{")
    if at < 0:
        return None
    depth, start = 0, at + len("\\boxed{")
    for i in range(start - 1, len(text)):
        depth += (text[i] == "{") - (text[i] == "}")
        if depth == 0:
            return text[start:i]
    return None


def norm(s):
    s = re.sub(r"\\(?:text|mathrm|textbf)\{([^{}]*)\}", r"\1", s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac"))
    s = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", s)
    for t in ("\\left", "\\right", "\\!", "\\,", "\\ ", "\\$", "$", "^\\circ", "^{\\circ}", "\\%", "%"):
        s = s.replace(t, "")
    return re.sub(r"(?<=\d),(?=\d{3}\b)", "", re.sub(r"\s+", "", s)).rstrip(".")


def gold(task, row):
    return row["answer"] if task == "math500" else row["answer"].split("####")[1]


def found(task, text):
    if task == "math500":
        return boxed(text)
    m = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return m[-1] if m else None


def main():
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=("make", "report"))
    a.add_argument("task", choices=TASKS)
    a.add_argument("answers", nargs="?")
    a.add_argument("--out")
    a.add_argument("--n", type=int)
    a.add_argument("--seed", type=int, default=0)
    a = a.parse_args()
    data, task = rows(a.task), TASKS[a.task]
    if a.mode == "make":
        idx = list(range(len(data)))
        if a.n:
            random.Random(a.seed).shuffle(idx)
        with open(a.out, "w") as f:
            for i in idx[: a.n]:
                f.write(json.dumps({"id": i, "user": task[5](data[i]), "budget": task[4]}) + "\n")
        return
    run = [json.loads(line) for line in open(a.answers)]
    n, mean = len(run), lambda f: sum(map(f, run)) / len(run)
    score, slots, halted, length = task[6]
    print(f"{a.task}, {n} questions        here  published")
    print(f"slots per question        {mean(lambda r: r['slots']):8.1f} {slots:8.1f}")
    print(f"block closed by the model {mean(lambda r: r['self_halted']):8.3f} {halted:8.3f}")
    print(f"answer tokens             {mean(lambda r: r['answer_tokens']):8.1f} {length:8.1f}")
    if a.task in ("math500", "gsm8k"):
        ok = 0
        for r in run:
            got = found(a.task, r["answer"])
            ok += got is not None and norm(got) == norm(gold(a.task, data[int(str(r["id"]).split("|")[-1])]))
        p = ok / n
        print(f"score (%)                 {100 * p:8.1f} {score:8.1f}   (+/- {196 * (p * (1 - p) / n) ** 0.5:.1f} at 95%)")


main()
