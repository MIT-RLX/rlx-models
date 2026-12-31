"""Float64 reference logits of a Dory 2.0 checkpoint (Marlin-4B-Dory).

    python -I scripts/marlin_dory_reference.py --model weights/lm/marlin-4b-dory \
        --prompt "What is 17 * 23? Give just the number." --loops 1 2 --out ref.safetensors
    python -I scripts/marlin_dory_reference.py --check crates/rlx-marlin/tests/fixtures/dory2_tiny

Needs torch, safetensors and tokenizers. Weights are read from the mapped file
one at a time, so memory stays at a few GB. The model follows NeMo Automodel's
Dory2 (`nemo_automodel/components/models/dory2`); `--check` compares it with
that project's own float64 fixture. The output holds `input_ids`, `logits.K`
(every position) and `greedy.K` (the argmax at each position).
"""

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

TEMPLATE = (
    "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n"
)


class Model:
    def __init__(self, path):
        self.c = json.loads((path / "config.json").read_text())
        self.files = {}
        for shard in sorted(path.glob("*.safetensors")):
            if shard.name != "reference.safetensors":
                f = safe_open(str(shard), "pt")
                self.files.update({k: f for k in f.keys()})

    def w(self, name):
        return self.files[name].get_tensor(name).double()

    def linear(self, name, x):
        out = x @ self.w(name + ".weight").T
        return out + self.w(name + ".bias") if name + ".bias" in self.files else out

    def rms(self, x, name):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.c["rms_norm_eps"]) * self.w(name)

    def attention(self, p, x):
        c, n = self.c, x.shape[0]
        d, kv = c["head_dim"], c["num_key_value_heads"]
        rep = c["num_attention_heads"] // kv
        q = self.linear(p + "q_proj", x).view(n, -1, d).transpose(0, 1)
        k = self.linear(p + "k_proj", x).view(n, kv, d).transpose(0, 1).repeat_interleave(rep, 0)
        v = self.linear(p + "v_proj", x).view(n, kv, d).transpose(0, 1).repeat_interleave(rep, 0)
        s = q @ k.transpose(1, 2) / math.sqrt(d)
        s = s.masked_fill(torch.ones(n, n, dtype=torch.bool).triu(1), -math.inf)
        return self.linear(p + "o_proj", (s.softmax(-1) @ v).transpose(0, 1).reshape(n, -1))

    def gdp(self, p, x):
        c, n = self.c, x.shape[0]
        m, hv, vd = c["linear_num_householder"], c["linear_num_value_heads"], c["linear_value_head_dim"]
        hk, kd, width = c["linear_num_key_heads"], c["linear_key_head_dim"], c["linear_conv_kernel_dim"]
        mixed = torch.cat([self.linear(p + s, x) for s in ("v_proj", "k_proj", "q_proj")], -1)
        conv = F.conv1d(F.pad(mixed.T[None], (width - 1, 0)), self.w(p + "conv1d.weight"), groups=mixed.shape[1])
        v, k, q = F.silu(conv[0].T).split([m * hv * vd, m * hk * kd, hk * kd], -1)

        def unit(t):
            t = t.reshape(*t.shape[:-1], hk, kd)
            return (t / torch.sqrt(t.square().sum(-1, keepdim=True) + 1e-6)).repeat_interleave(hv // hk, -2)

        v, k, q = v.view(n, m, hv, vd), unit(k.view(n, m, hk * kd)), unit(q) / math.sqrt(kd)
        g = -torch.exp(self.w(p + "A_log")) * F.softplus(self.linear(p + "a_proj", x) + self.w(p + "dt_bias"))
        beta = torch.sigmoid(self.linear(p + "b_proj", x)).view(n, m, hv)
        state, out = x.new_zeros(hv, kd, vd), []
        for t in range(n):
            state = state * g[t].exp()[:, None, None]
            for s in range(m):
                err = v[t, s] - torch.einsum("hkv,hk->hv", state, k[t, s])
                state = state + beta[t, s][:, None, None] * k[t, s][:, :, None] * err[:, None, :]
            out.append(torch.einsum("hkv,hk->hv", state, q[t]))
        y = torch.stack(out).reshape(n, -1) * F.silu(self.linear(p + "z_proj", x))
        y = y.view(n, hk, -1)
        y = (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + c["rms_norm_eps"])).reshape(n, -1)
        return self.linear(p + "out_proj", y * self.w(p + "norm.weight"))

    def layer(self, i, x, cond):
        p = f"model.layers.{i}."
        h, gate = self.rms(x, p + "norm.weight"), 1.0
        if cond is not None:
            q = p + "loop_conditioning."
            h = (1 + self.linear(q + "gamma_head", cond)) * h + self.linear(q + "beta_head", cond)
            h = h + self.linear(q + "up_proj", self.linear(q + "adapter_gate", cond) * self.linear(q + "down_proj", h))
            gate = 1 + self.linear(q + "gate_head", cond)
        kind = self.c["layer_types"][i]
        if kind == "linear_attention":
            h = self.gdp(p + "mixer.", h)
        elif kind == "full_attention":
            h = self.attention(p + "mixer.", h)
        else:
            h = self.linear(p + "mixer.down_proj", F.relu(self.linear(p + "mixer.up_proj", h)).square())
        return x + h * gate

    def forward(self, ids, loops):
        c = self.c
        first, last = c["n_input_layers"], c["n_input_layers"] + c["n_recurrent_layers"]
        dim, most = c["loop_conditioning_hidden_size"], c["loop_conditioning_max_loops"]

        def wave(v):
            a = 100.0 * v * torch.exp(-math.log(100.0) * torch.arange(dim // 2).double() / (dim // 2))
            return torch.cat([a.cos(), a.sin()])

        conds = []
        for t in range(loops + 1):
            e = torch.cat([wave(min((t + 1) / loops, 1.0)), wave(min(loops, most) / most)])
            conds.append(self.linear("model.loop_conditioner.mlp.2", F.silu(self.linear("model.loop_conditioner.mlp.0", e))))
        x = self.files["model.embed_tokens.weight"].get_tensor("model.embed_tokens.weight")[ids].double()
        for i in range(first):
            x = self.layer(i, x, None)
        input_h = state = x
        seam = "model.loop_seam."
        for t in range(loops):
            cond, entry = conds[t], state + input_h
            x = entry
            if t > 0:
                x = (1 + self.linear(seam + "entry_gamma", cond)) * self.rms(entry, seam + "entry_norm.weight")
                x = x + self.linear(seam + "entry_beta", cond) + self.linear(seam + "input_mix", cond) * input_h
            for i in range(first, last):
                x = self.layer(i, x, cond)
            step = torch.sigmoid(self.linear("model.state_update.proj", entry))
            step = step * F.softplus(self.w("model.state_update.base_alpha_raw"))
            state = state + (float(t == 0) + self.linear(seam + "exit_gate", cond)) * step * (x - state)
        x = state
        for i in range(last, c["num_hidden_layers"]):
            x = self.layer(i, x, conds[loops])
        return self.linear("lm_head", self.rms(x, "model.norm_f.weight"))


@torch.no_grad()
def main():
    a = argparse.ArgumentParser()
    a.add_argument("--check", type=Path)
    a.add_argument("--model", type=Path)
    a.add_argument("--prompt", default="What is 17 * 23? Give just the number.")
    a.add_argument("--loops", type=int, nargs="+", default=[1, 2])
    a.add_argument("--out", type=Path)
    a = a.parse_args()
    if a.check:
        model = Model(a.check)
        with safe_open(str(a.check / "reference.safetensors"), "pt") as f:
            ids, at = f.get_tensor("input_ids"), 0
            for n in (11, 3, 1):
                for loops in (1, 3):
                    want = f.get_tensor(f"logits.{loops}")[at : at + n]
                    got = model.forward(ids[at : at + n], loops)
                    print(f"{n} ids, {loops} loops: max |diff| {(got.float() - want).abs().max():.2e}")
                at += n
        return
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(a.model / "tokenizer.json"))
    ids = torch.tensor(tok.encode(TEMPLATE.format(a.prompt), add_special_tokens=False).ids)
    model, out = Model(a.model), {"input_ids": ids}
    for loops in a.loops:
        logits = model.forward(ids, loops)
        out[f"logits.{loops}"] = logits.float().contiguous()
        out[f"greedy.{loops}"] = logits.argmax(-1)
        print(f"{len(ids)} ids, {loops} loops: next {tok.decode([int(logits[-1].argmax())])!r}", flush=True)
    save_file(out, str(a.out))


main()
