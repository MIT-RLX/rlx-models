#!/usr/bin/env python3
"""Compare the browser self-test report with the native one (selftest.sh).

Each report is the last JSON line of its file:

- `gradient`: [objective, d objective / d image...] on the fixed test card.
  The real check: cosine > 0.99999 and max |diff| < 1e-3 of max |g|.
- `objectives`, `frame`: a short free-running dream (2 octaves x 3 steps),
  checking the loop end to end. Its trajectory is chaotic: normalized ascent
  amplifies rounding step by step, so two *native* backends already part ways
  (SigLIP 2, CPU vs Metal: objectives 1.22 vs 1.33 after one step, final
  frames 8.5/255 apart; GoogLeNet stays within ~0.3%), and with jitter a ViT
  (not shift-invariant) need not even rise over 3 steps (DINOv2-S drops in
  both runs). Compared is what is deterministic: step 0 (same input) to 1e-5,
  and every objective finite. Later steps are reported, not compared.
"""
import json
import math
import sys


def last_json(path):
    lines = [l for l in open(path).read().splitlines() if l.strip().startswith("{")]
    if not lines:
        sys.exit(f"{path}: no report (did the page load? see the browser console)")
    return json.loads(lines[-1])


web, native = last_json(sys.argv[1]), last_json(sys.argv[2])
if "error" in web:
    sys.exit(f"browser error: {web['error']}")
gw, gn = web["gradient"], native["gradient"]
assert len(gw) == len(gn), (len(gw), len(gn))
obj_rel = abs(gw[0] - gn[0]) / abs(gn[0])
a, b = gw[1:], gn[1:]
dot = sum(x * y for x, y in zip(a, b))
na = sum(x * x for x in a) ** 0.5
nb = sum(y * y for y in b) ** 0.5
cos = dot / (na * nb)
gmax = max(abs(y) for y in b)
gdiff = max(abs(x - y) for x, y in zip(a, b))
ow, on = web["objectives"], native["objectives"]
assert len(ow) == len(on), (len(ow), len(on))
worst = max(abs(a - b) / max(abs(b), 1e-12) for a, b in zip(ow, on))
fw, fn = web["frame"], native["frame"]
assert len(fw) == len(fn), (len(fw), len(fn))
dmax = max(abs(a - b) for a, b in zip(fw, fn))
dmean = sum(abs(a - b) for a, b in zip(fw, fn)) / len(fn)
print(f"browser ({web.get('model', 'googlenet')}, {web['backend']}, {web.get('seconds', 0):.1f} s) vs native:")
print(f"  gradient: objective rel {obj_rel:.1e}, cosine {cos:.8f}, max |diff| {gdiff:.2e} of {gmax:.2e}")
for i, (a, b) in enumerate(zip(ow, on)):
    print(f"  step {i}: objective {a:.6f} vs {b:.6f}")
print(f"  (free-running: worst objective rel diff {worst:.2e}; final frame max |Δ| {dmax}/255, mean {dmean:.3f})")
first = abs(ow[0] - on[0]) / abs(on[0])
finite = all(math.isfinite(x) for x in ow + on)
print(f"  step 0 objective rel diff {first:.1e}; all objectives finite: {finite}")
ok = obj_rel < 1e-5 and cos > 0.99999 and gdiff < 1e-3 * gmax and first < 1e-5 and finite
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
