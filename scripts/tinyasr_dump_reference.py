#!/usr/bin/env python3
"""Reference data for rlx-tinyasr from the authors' own runtime.

The reference is github.com/dkaraush/tinyasr (GPL-3.0), pinned to COMMIT, with one module
added that prints what the tests compare, and with its polynomials for exp, ln and tanh
(relative error 2e-7, which small random models blow up to 3e-5) replaced by libm's. Its
integer kernels round the activations to int8, which rlx does not, so the numbers to compare
with come from the same pack with every weight widened to f32 (`expand`): there the runtime
computes in f32 throughout.

    tinyasr_dump_reference.py build   DIR                    # clone, patch, cargo build -> DIR/target/release/dump
    tinyasr_dump_reference.py expand  pack.tzf[.gz] out.tzf  # the pack in f32
    tinyasr_dump_reference.py float   CKPT_DIR out.tzf       # checkpoints/float32/<name> as an f32 pack
    tinyasr_dump_reference.py net     DUMP model.tzf vad.onnx LANG audio.wav out.safetensors [beam]
    tinyasr_dump_reference.py tiny    DUMP vad.onnx crates/rlx-tinyasr/tests/fixtures

Needs numpy and safetensors.
"""
import gzip
import json
import os
import struct
import subprocess
import sys
import tempfile
import wave

import numpy as np

REPO, COMMIT = "https://github.com/dkaraush/tinyasr", "39021c5372df3d311c9968583c60331e03ab097b"
SKIP = ("simple_am_proj", "simple_lm_proj", "ctc_output", "attention_decoder")

DUMP_RS = r'''//! Reference dumps (added to the pinned runtime by scripts/tinyasr_dump_reference.py).
use crate::{Event, Files, Models, Options, Session, Transcription, Word};
use std::io::Write;

fn json(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            c if (c as u32) < 32 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}
fn words(ws: &[Word]) -> String {
    let v: Vec<String> = ws.iter().map(|w| format!("[{},{},{},{}]", json(&w.text), w.start, w.end, w.join)).collect();
    format!("[{}]", v.join(","))
}
fn f32s(p: &str) -> Vec<f32> {
    std::fs::read(p).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}
fn put(p: &str, v: &[f32]) {
    let mut f = std::fs::File::create(p).unwrap();
    for x in v {
        f.write_all(&x.to_le_bytes()).unwrap();
    }
}
fn toks(t: &[crate::model::Token]) -> String {
    let v: Vec<String> = t.iter().map(|t| format!("[{},{},{}]", t.id, t.frame, t.logp)).collect();
    format!("[{}]", v.join(","))
}

/// dump MODE model.tzf vad.onnx lang beam pcm.f32 [chunk_ms | out prefix]
pub fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (asr, vad) = (std::fs::read(&a[1]).unwrap(), std::fs::read(&a[2]).unwrap());
    let m = Models::load(Files { asr: &asr, vad: &vad }).unwrap();
    let beam: usize = a[4].parse().unwrap();
    match a[0].as_str() {
        "file" => {
            for p in &a[5..] {
                let x = f32s(p);
                let t0 = std::time::Instant::now();
                let mut t = Transcription::new(&m, &a[3], beam).unwrap();
                t.push(&x);
                t.finish();
                let v: Vec<String> = t.by_ref().map(|w| words(&w)).collect();
                println!("{{\"pcm\":{},\"secs\":{},\"pieces\":[{}]}}", json(p), t0.elapsed().as_secs_f64(), v.join(","));
            }
        }
        "live" => {
            let ms: usize = a[6].parse().unwrap();
            let x = f32s(&a[5]);
            let low_cpu = std::env::var("TINYASR_LOW_CPU").is_ok();
            let decode_rtf = if low_cpu { 0.5 } else { 0.1 };
            let mut s = Session::new(&m, &a[3], Options { beam, low_cpu, decode_rtf, ..Default::default() }).unwrap();
            let mut ev = Vec::new();
            for c in x.chunks(16 * ms) {
                ev.push(s.push(c));
            }
            ev.push(s.finish());
            for (i, e) in ev.iter().enumerate() {
                for e in e {
                    match e {
                        Event::Commit(w) => println!("{{\"push\":{i},\"commit\":{}}}", words(w)),
                        Event::Partial { open, tail } => println!("{{\"push\":{i},\"open\":{},\"tail\":{}}}", words(open), words(tail)),
                        Event::Eou { at, p } => println!("{{\"push\":{i},\"eou\":[{at},{p}]}}"),
                        Event::Replace(_) => {}
                    }
                }
            }
        }
        "net" => {
            let x = f32s(&a[5]);
            let lang = m.one_lang(&a[3]).unwrap();
            let n = crate::fbank::Fbank::num_frames(x.len());
            put(&format!("{}.fbank", a[6]), &crate::fbank::Fbank::new().frames(&x, 0, n));
            let (enc, te) = m.asr.encode_audio(&x, lang).unwrap();
            put(&format!("{}.enc", a[6]), &enc);
            let g = m.asr.search(&enc, te, lang, 1, false, None);
            let b = m.asr.search(&enc, te, lang, beam, false, None);
            let p = m.asr.head_on(&enc, te, lang).1;
            let mut s = m.asr.stream(lang);
            s.keep_enc = true;
            let mut st = Vec::new();
            for c in x.chunks(640) {
                st.extend(s.accept(c));
            }
            st.extend(s.finish());
            put(&format!("{}.live", a[6]), &s.enc);
            let mut vs = crate::VadState::new();
            let v: Vec<f32> = x.chunks_exact(512).map(|c| m.vad.chunk(&mut vs, c)).collect();
            put(&format!("{}.vad", a[6]), &v);
            println!("{{\"te\":{te},\"greedy\":{},\"beam\":{},\"live\":{},\"eou\":{}}}", toks(&g), toks(&b), toks(&st), p.map_or("null".into(), |p| p.to_string()));
        }
        m => panic!("mode {m}"),
    }
}
'''


def build(out):
    def run(*c, **k):
        subprocess.run(c, check=True, **k)

    run("git", "clone", "-q", REPO, out)
    run("git", "-C", out, "checkout", "-q", COMMIT)
    with open(f"{out}/src/dump.rs", "w") as f:
        f.write(DUMP_RS)
    os.makedirs(f"{out}/src/bin", exist_ok=True)
    with open(f"{out}/src/bin/dump.rs", "w") as f:
        f.write("fn main() {\n    tinyasr::dump::main();\n}\n")

    def patch(path, a, b):
        t = open(path).read()
        assert a in t, (path, a)
        open(path, "w").write(t.replace(a, b, 1))

    patch(f"{out}/src/lib.rs", "\nmod compat;", "\nmod compat;\npub mod dump;")
    # Live sessions space their re-decodes by the wall clock; without one by the audio's length,
    # which is repeatable.
    patch(
        f"{out}/src/session.rs",
        "fn now(&self) -> Option<f64> {",
        'fn now(&self) -> Option<f64> {\n        if std::env::var("TINYASR_NOCLOCK").is_ok() {\n            return None;\n        }',
    )
    # Speech probabilities from a file, for the small models (which hear noise).
    patch(
        f"{out}/src/vad.rs",
        "pub fn chunk(&self, st: &mut VadState, x: &[f32]) -> f32 {",
        """pub fn chunk(&self, st: &mut VadState, x: &[f32]) -> f32 {
        if let Ok(p) = std::env::var("TINYASR_VAD") {
            static AT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let b = std::fs::read(p).unwrap();
            let i = 4 * AT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return b.get(i..i + 4).map_or(0.0, |b| f32::from_le_bytes(b.try_into().unwrap()));
        }""",
    )
    path = f"{out}/src/kernels.rs"
    t = open(path).read()
    for f in ("exp", "ln", "tanh"):
        head = f"pub fn {f}(x: f32) -> f32 {{\n"
        a = t.index(head) + len(head)
        t = t[:a] + f"    x.{f}()" + t[t.index("\n}\n", a) :]
    open(path, "w").write(t)
    run("cargo", "build", "--release", "--bin", "dump", cwd=out)


# ---------------------------------------------------------------------------- .tzf


def read_tzf(path):
    """magic, settings, text settings, {name: array | (codes, bits, group, scales, f16)}, pieces"""
    b = open(path, "rb").read()
    if b[:2] == b"\x1f\x8b":
        b = gzip.decompress(b)
    p = 4

    def take(fmt):
        nonlocal p
        v = struct.unpack_from("<" + fmt, b, p)[0]
        p += struct.calcsize(fmt)
        return v

    def text():
        nonlocal p
        n = take("H")
        p += n
        return b[p - n : p].decode()

    def raw(n):
        nonlocal p
        p += -p % 4
        p += n
        return b[p - n : p]

    magic = b[:4]
    cfg = {text(): take("i") for _ in range(take("I"))}
    txt = {text(): text() for _ in range(take("I"))} if magic >= b"TZF3" else {}
    t = {}
    for _ in range(take("I")):
        name = text()
        quant = magic >= b"TZF2" and take("B") == 1
        dims = [take("I") for _ in range(take("B"))]
        n = int(np.prod(dims))
        if not quant:
            t[name] = np.frombuffer(raw(4 * n), "<f4").reshape(dims)
            continue
        bits, group, half = take("B"), take("I"), take("B")
        row = -(-(n // dims[0]) // group) * group
        codes = np.frombuffer(raw(dims[0] * row if bits == 8 else (dims[0] * row + 1) // 2), np.uint8)
        if bits == 4:
            codes = np.stack([codes & 15, codes >> 4], 1).reshape(-1)[: dims[0] * row].astype(np.int8) - 8
        ns = dims[0] * row // group
        sc = np.frombuffer(raw(ns * (2 if half else 4)), "<f2" if half else "<f4").astype(np.float32)
        w = codes.view(np.int8).astype(np.float32).reshape(ns, group) * sc[:, None]
        t[name] = w.reshape(dims[0], row)[:, : n // dims[0]].reshape(dims)
    pieces = [text() for _ in range(take("I"))]
    assert p == len(b)
    return magic, cfg, txt, t, pieces


def write_tzf(path, magic, cfg, txt, tensors, pieces, quant=lambda name, a: None):
    """`quant(name, array)`: (bits, group, f16 scales) to store it as integers, else None."""
    o = bytearray(magic)

    def text(s):
        s = s.encode()
        o.extend(struct.pack("<H", len(s)) + s)

    def raw(b):
        o.extend(b"\0" * (-len(o) % 4) + b)

    o += struct.pack("<I", len(cfg))
    for k, v in cfg.items():
        text(k)
        o += struct.pack("<i", v)
    if magic >= b"TZF3":
        o += struct.pack("<I", len(txt))
        for k, v in txt.items():
            text(k)
            text(v)
    o += struct.pack("<I", len(tensors))
    for k, a in tensors.items():
        text(k)
        q = quant(k, a)
        if magic >= b"TZF2":
            o.append(1 if q else 0)
        o += struct.pack(f"<B{a.ndim}I", a.ndim, *a.shape)
        if not q:
            raw(a.astype("<f4").tobytes())
            continue
        bits, group, half = q
        o += struct.pack("<BIB", bits, group, half)
        w = a.reshape(a.shape[0], -1)
        w = np.pad(w, ((0, 0), (0, -w.shape[1] % group))).reshape(-1, group)
        top = 7 if bits == 4 else 127
        sc = np.maximum(np.abs(w).max(1), 1e-6) / top
        sc = sc.astype("<f2" if half else "<f4")
        c = np.clip(np.rint(w / sc[:, None].astype(np.float32)), -top, top).astype(np.int8).reshape(-1)
        if bits == 4:
            c = (c + 8).astype(np.uint8)
            c = np.append(c, [8] * (len(c) % 2)).astype(np.uint8)
            raw((c[::2] | c[1::2] << 4).astype(np.uint8).tobytes())
        else:
            raw(c.tobytes())
        raw(sc.tobytes())
    o += struct.pack("<I", len(pieces))
    for s in pieces:
        text(s)
    open(path, "wb").write(o)


def expand(src, out):
    write_tzf(out, *read_tzf(src))


def from_float(d, out):
    from safetensors.numpy import load_file

    has = lambda f: os.path.exists(os.path.join(d, f))
    name = next(f for f in ("model.safetensors", "model.dequantized.safetensors") if has(f))
    t = {k: v for k, v in load_file(os.path.join(d, name)).items() if not k.startswith(SKIP)}
    if has("eou_head.dequantized.safetensors"):
        t.update(load_file(os.path.join(d, "eou_head.dequantized.safetensors")))
    c = json.load(open(os.path.join(d, "runtime_config.json" if has("runtime_config.json") else "config.json")))
    cfg, txt = c["runtime_config"], c["text_config"]
    pieces = c.get("tokens") or json.load(open(os.path.join(d, "tokens.json")))
    if isinstance(pieces, dict):
        pieces = pieces.get("tokens") or [p for p, _ in sorted(pieces.items(), key=lambda kv: kv[1])]
    if txt.get("arch") == "zapformer":
        for k in t:
            if k.startswith("encoder.encoders.") and k.endswith(".proj.weight"):
                t[k] = t[k] * np.float32((t[k].shape[1] ** -0.5) / 0.3)
    rows = t["joiner.output_linear.weight"].shape[0]
    if rows < len(pieces):  # blocks of unused tokens are left out of these files
        size, shared = cfg["lang_size"], cfg["shared"]
        keep = list(range(shared))
        for a in range(shared, len(pieces), size):
            if set(pieces[a : a + size]) != {"<unused>"}:
                keep += range(a, min(a + size, len(pieces)))
        assert len(keep) == rows, (len(keep), rows)
        for k in ("decoder.embedding.weight", "joiner.output_linear.weight", "joiner.output_linear.bias"):
            full = np.zeros((len(pieces), *t[k].shape[1:]), np.float32)
            full[keep] = t[k]
            t[k] = full
    write_tzf(out, c["format"].encode(), cfg, txt, {k: np.asarray(v, np.float32) for k, v in t.items()}, pieces)


# ---------------------------------------------------------------------------- runs


def run_net(dump, model, vad, lang, beam, pcm):
    with tempfile.TemporaryDirectory() as d:
        np.asarray(pcm, "<f4").tofile(f"{d}/a.f32")
        out = subprocess.run(
            [dump, "net", model, vad, lang, str(beam), f"{d}/a.f32", f"{d}/o"], check=True, capture_output=True, text=True
        )
        r = json.loads(out.stdout)
        arr = {k: np.fromfile(f"{d}/o.{k}", "<f4") for k in ("fbank", "enc", "live", "vad")}
    arr["enc"] = arr["enc"].reshape(r["te"], -1)
    arr["live"] = arr["live"].reshape(-1, arr["enc"].shape[1])
    arr["fbank"] = arr["fbank"].reshape(-1, 80)
    for k in ("greedy", "beam", "live"):
        arr["tok_" + k] = np.asarray(r[k], np.float32).reshape(-1, 3)
    arr["eou"] = np.asarray([-1.0 if r["eou"] is None else r["eou"]], np.float32)
    return arr


def run_sessions(dump, model, vad, lang, beam, pcm, probs=None):
    """The words of the recording, and the events of the same as a live stream in 80 ms pieces, as
    by default and to save CPU: gzipped JSON."""
    env = dict(os.environ, TINYASR_NOCLOCK="1")
    with tempfile.TemporaryDirectory() as d:
        np.asarray(pcm, "<f4").tofile(f"{d}/a.f32")
        if probs is not None:
            np.asarray(probs, "<f4").tofile(f"{d}/vad")
            env["TINYASR_VAD"] = f"{d}/vad"

        def run(mode, *more, **low):
            c = [dump, mode, model, vad, lang, str(beam), f"{d}/a.f32", *more]
            return subprocess.run(c, check=True, capture_output=True, text=True, env=env | low).stdout

        words = [w for p in json.loads(run("file"))["pieces"] for w in p]
        live, low = ([json.loads(x) for x in run("live", "80", **e).splitlines()] for e in ({}, {"TINYASR_LOW_CPU": "1"}))
    text = {"json.file": words, "json.live": live, "json.low": low}
    return {k: np.frombuffer(gzip.compress(json.dumps(v).encode(), 9, mtime=0), np.uint8) for k, v in text.items()}


def read_wav(path):
    w = wave.open(path)
    assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)
    return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768


def net(dump, model, vad, lang, wav, out, beam=4):
    from safetensors.numpy import save_file

    pcm = read_wav(wav)
    r = {"pcm": pcm, **run_net(dump, model, vad, lang, beam, pcm), **run_sessions(dump, model, vad, lang, beam, pcm)}
    save_file(r, out, metadata=dict(lang=lang, commit=COMMIT))


# ---------------------------------------------------------------------------- tiny random models


def tiny_zipformer(rng, tdt, chunk, langs, head):
    dims, layers, ds, heads, kern = [16, 32, 24], [1, 2, 1], [1, 2, 4], [2, 2, 4], [7, 5, 5]
    qd, vd, pd, pos, dec, join = 8, 4, 4, 16, 32, 32
    shared, size = 16, 20
    vocab = shared + size * len(langs)
    cfg = dict(shared=shared, lang_size=size, n_langs=len(langs), vocab=vocab, pos_dim=pos, decoder_dim=dec)
    cfg |= dict(joiner_dim=join, context=2, blank=0, left_context=32, chunk=chunk, n_stacks=len(dims))
    t = {}

    def lin(name, n, k, bias=True, std=0.7):
        t[name + ".weight"] = rng.normal(0, std / k**0.5, (n, k))
        if bias:
            t[name + ".bias"] = rng.normal(0, 0.1, n)

    def conv(name, *shape):
        t[name + ".weight"] = rng.normal(0, 0.7 / np.prod(shape[1:]) ** 0.5, shape)
        t[name + ".bias"] = rng.normal(0, 0.1, shape[0])

    def norm(name, d):
        t[name + ".bias"] = rng.normal(0, 0.1, d)
        t[name + ".log_scale"] = np.array(-0.3)

    e = "encoder_embed."
    for n, *s in (("conv.0", 8, 1, 3, 3), ("conv.4", 32, 8, 3, 3), ("conv.7", 128, 32, 3, 3)):
        conv(e + n, *s)
    conv(e + "convnext.depthwise_conv", 128, 1, 7, 7)
    conv(e + "convnext.pointwise_conv1", 32, 128, 1, 1)
    conv(e + "convnext.pointwise_conv2", 128, 32, 1, 1)
    lin(e + "out", dims[0], 128 * 19)
    norm(e + "out_norm", dims[0])
    for s, d in enumerate(dims):
        for k, v in dict(encoder_dim=d, num_encoder_layers=layers[s], downsampling_factor=ds[s], num_heads=heads[s],
                         query_head_dim=qd, value_head_dim=vd, pos_head_dim=pd, cnn_module_kernel=kern[s],
                         feedforward_dim=2 * d).items():
            cfg[f"{k}.{s}"] = v
        base = f"encoder.encoders.{s}" + ("" if ds[s] == 1 else ".encoder")
        if ds[s] > 1:
            t[f"encoder.encoders.{s}.downsample.bias"] = rng.normal(0, 0.3, ds[s])
            t[f"encoder.encoders.{s}.out_combiner.bypass_scale"] = rng.uniform(0.2, 0.9, d)
        for l in range(layers[s]):
            p = f"{base}.layers.{l}."
            lin(p + "self_attn_weights.in_proj", 2 * heads[s] * qd + heads[s] * pd, d, std=1.5)
            lin(p + "self_attn_weights.linear_pos", heads[s] * pd, pos, False)
            for a in "12":
                lin(p + f"self_attn{a}.in_proj", heads[s] * vd, d)
                lin(p + f"self_attn{a}.out_proj", d, heads[s] * vd)
                c = p + f"conv_module{a}."
                lin(c + "in_proj", 2 * d, d)
                lin(c + "out_proj", d, d)
                half = kern[s] // 2 + 1
                conv(c + "depthwise_conv.causal_conv", d, 1, half)
                conv(c + "depthwise_conv.chunkwise_conv", d, 1, kern[s])
                t[c + "depthwise_conv.chunkwise_conv_scale"] = rng.normal(0, 0.3, (2, d, kern[s]))
            for f, w in (("1", 24), ("2", 32), ("3", 40)):
                lin(p + f"feed_forward{f}.in_proj", w, d)
                lin(p + f"feed_forward{f}.out_proj", d, w)
            hid = 3 * d // 4
            lin(p + "nonlin_attention.in_proj", 3 * hid, d)
            lin(p + "nonlin_attention.out_proj", d, hid)
            norm(p + "norm", d)
            t[p + "bypass_scale"] = np.full(d, 0.5)  # in the real files too; nothing reads it
            t[p + "bypass.bypass_scale"] = rng.uniform(0.2, 0.9, d)
            t[p + "bypass_mid.bypass_scale"] = rng.uniform(0.2, 0.9, d)
    t["encoder.downsample_output.bias"] = rng.normal(0, 0.3, 2)
    enc = max(dims)
    t["decoder.embedding.weight"] = rng.normal(0, 1, (vocab, dec))
    t["decoder.conv.weight"] = rng.normal(0, 0.4, (dec, 4, 2))
    lin("joiner.encoder_proj", join, enc, std=6)
    lin("joiner.decoder_proj", join, dec, std=2)
    lin("joiner.output_linear", vocab, join, std=4)
    t["joiner.output_linear.bias"][0] += 2.0
    t["lang_embed.weight"] = rng.normal(0, 0.3, (16, dims[0]))
    if tdt:
        lin("joiner.duration_linear", 5, join, std=3)
        t["joiner.output_linear.bias"][0] -= 3.0
        t["lang_dec.weight"] = rng.normal(0, 0.3, (16, dec))
        for n, k in (("ih", dec), ("hh", 24)):
            t[f"decoder.lstm.weight_{n}_l0"] = rng.normal(0, 0.2, (96, k))
            t[f"decoder.lstm.bias_{n}_l0"] = rng.normal(0, 0.1, 96)
        t["decoder.lstm_proj.weight"] = rng.normal(0, 0.2, (dec, 24))
        t["decoder.lstm_gate_m.g"] = np.array(0.8)
    if head:
        lin("eou_head.e.0", 16, enc)
        t["eou_head.pos"] = rng.normal(0, 0.1, (50, 16))
        lin("eou_head.att", 1, 16)
        lin("eou_head.d.0", 12, dec)
        lin("eou_head.out.0", 16, 44)
        lin("eou_head.out.2", 1, 16)
    return cfg, t


def tiny_zapformer(rng, langs):
    dims, layers, ds, heads, kern = [16, 32, 24], [1, 2, 1], [1, 2, 4], [2, 4, 2], [7, 7, 0]
    qd, vd, pd, dec, join = 8, 8, 4, 32, 32
    shared, size = 36, 0
    cfg = dict(arch=1, n_stacks=len(dims), output_downsampling_factor=2, left_context=32, chunk=16, context=6)
    cfg |= dict(dec_conv2_k=4, n_langs=len(langs), shared=shared, lang_size=size, first_block_all=1)
    t = {}

    def lin(name, n, k, bias=True, std=0.7):
        t[name + ".weight"] = rng.normal(0, std / k**0.5, (n, k))
        if bias:
            t[name + ".bias"] = rng.normal(0, 0.1, n)

    def conv(name, *shape):
        t[name + ".weight"] = rng.normal(0, 0.7 / np.prod(shape[1:]) ** 0.5, shape)
        t[name + ".bias"] = rng.normal(0, 0.1, shape[0])

    e = "encoder_embed."
    for n, *s in (("conv.0", 16, 1, 3, 3), ("conv.3", 64, 16, 3, 3), ("conv.5", 128, 64, 3, 3)):
        conv(e + n, *s)
    conv(e + "convnext.depthwise_conv", 128, 1, 7, 7)
    conv(e + "convnext.pointwise_conv1", 32, 128, 1, 1)
    conv(e + "convnext.pointwise_conv2", 128, 32, 1, 1)
    lin(e + "out", dims[0], 128 * 19)
    for s, d in enumerate(dims):
        for k, v in dict(encoder_dim=d, num_encoder_layers=layers[s], downsampling_factor=ds[s], num_heads=heads[s],
                         query_head_dim=qd, value_head_dim=vd, pos_head_dim=pd, cnn_module_kernel=kern[s]).items():
            cfg[f"{k}.{s}"] = v
        base = f"encoder.encoders.{s}"
        t[base + ".proj.weight"] = rng.normal(0, 0.7 / d**0.5, (d, dims[0] * ds[s]))
        t[base + ".input_scale"] = np.array([0.7])
        t[base + ".residual_scales"] = rng.uniform(0.2, 0.6, layers[s] + 1)
        for l in range(layers[s]):
            p = f"{base}.layers.{l}."
            a, h = p + "self_attn.", heads[s]
            t[a + "in_norm.scale"], t[a + "in_norm.eps"] = np.array([1.2]), np.array([0.1])
            lin(a + "qkp_in_proj", h * (2 * qd + pd), d, std=1.5)
            t[a + "rel_pos.weight"] = rng.normal(0, 0.3, (h, pd, 128))
            lin(a + "vg_in_proj", 3 * h * vd, d)
            lin(a + "out_proj", d, h * vd)
            t[a + "weighted_mean.weights"] = rng.normal(0, 0.3, h * vd)
            for f in "12" if kern[s] else "1":
                lin(p + f"feed_forward{f}.in_proj", 2 * d, d)
                lin(p + f"feed_forward{f}.out_proj", d, 2 * d)
            if kern[s]:
                c = p + "conv_module."
                lin(c + "in_proj", 2 * d, d)
                t[c + "depthwise_conv.weight"] = rng.normal(0, 0.3, (d, 1, kern[s]))
                t[c + "weighted_mean.weights"] = rng.normal(0, 0.3, d)
                lin(c + "out_proj", d, d)
            for k, v in dict(scale=1.1, offset=0.2, ballast_rms=0.8, ballast_frames=0.3).items():
                t[p + "norm." + k] = np.array([v])
    enc = 2 * dims[0]
    t["encoder.out_norm.scale"], t["encoder.out_norm.eps"] = np.array([1.3]), np.array([0.1])
    t["decoder.embedding.weight"] = rng.normal(0, 1, (shared, dec))
    t["decoder.conv.weight"] = rng.normal(0, 0.4, (dec, 4, 3))
    t["decoder.conv2_dw.weight"], t["decoder.conv2_dw.bias"] = rng.normal(0, 0.4, (dec, 1, 4)), rng.normal(0, 0.1, dec)
    lin("decoder.conv2_in", dec, dec)
    lin("decoder.conv2_out", dec, dec // 2, False)
    t["decoder.conv2_gate.g"] = np.array([0.9])
    lin("joiner.encoder_proj", join, enc, std=3)
    lin("joiner.decoder_proj", join, dec, std=2)
    lin("joiner.output_linear", shared, join, std=4)
    t["joiner.output_linear.bias"][0] += 2.0
    lin("joiner.duration_linear", 5, join, std=3)
    t["lang_embed.weight"], t["lang_dec.weight"] = rng.normal(0, 0.3, (16, dims[0])), rng.normal(0, 0.3, (16, dec))
    return cfg, t


def tiny(dump, vad, out):
    from safetensors.numpy import save_file

    os.makedirs(out, exist_ok=True)
    letters = "abcdefghijklmnopqrstuvwxyz"

    def quant(name, a):
        if a.ndim < 2 or name.endswith("rel_pos.weight") or name.endswith(".proj.weight") or name == "eou_head.pos":
            return None
        k = a.size // a.shape[0]
        if name.startswith("encoder.encoders") or name.startswith("eou_head"):
            return (4, 64, 1)
        return (8, k, 0)

    for name, seed, magic, build_ in (
        ("rnnt", 3, b"TZF3", lambda r: (*tiny_zipformer(r, False, 16, ["en", "es"], True), {"lang.0": "en", "lang.1": "es"})),
        ("tdt", 5, b"TZF6", lambda r: (*tiny_zipformer(r, True, 32, ["en", "ru", "zh"], False),
                                       {"lang.0": "en", "lang.1": "ru", "lang.1.own": "d", "lang.2": "zh", "lang.2.full_stop": "。",
                                        "lang.2.units": "char", "lang.2.ends": "。？！", "lang.2.trim": "，、；："})),
        ("zap", 7, b"TZF7", lambda r: (*tiny_zapformer(r, ["el"]), {"arch": "zapformer", "lang.0": "el", "vad_on": "0.4"})),
    ):
        rng = np.random.default_rng(seed)
        cfg, t, txt = build_(rng)
        t = {k: np.asarray(v, np.float32) for k, v in t.items()}
        vocab = t["joiner.output_linear.weight"].shape[0]
        pieces = ["<blk>", "<sos/eos>", "<unk>", "▁", ",", ".", "?"]
        i = 0
        while len(pieces) < vocab:
            pieces.append(("▁" if i % 3 == 0 else "") + letters[i % 26] + letters[i * 7 % 26])
            i += 1
        # one second of tones and noise, a pause, and more
        n = 16000 * 26 // 10
        x = np.arange(n) / 16000
        pcm = 0.2 * np.sin(2 * np.pi * (200 + 300 * x) * x) + 0.1 * np.sin(2 * np.pi * 1200 * x) * np.sin(9 * x)
        pcm = (pcm + rng.normal(0, 0.05, n)) * (0.3 + np.abs(np.sin(3 * x)))
        pcm = (np.rint(np.clip(pcm, -1, 1) * 32767) / 32768).astype(np.float32)
        with tempfile.TemporaryDirectory() as d:
            write_tzf(f"{d}/q.tzf", magic, cfg, txt, t, pieces, quant)
            expand(f"{d}/q.tzf", f"{d}/f.tzf")
            lang = txt["lang.1"] if "lang.1" in txt else txt["lang.0"]
            r = run_net(dump, f"{d}/f.tzf", vad, lang, 4, pcm)
            # the sound three times over, with pauses of 0.5, 0.9 and 1.8 s
            t = np.arange(3 * n // 512) * 0.032
            quiet = ((t > 1.2) & (t < 1.7)) | ((t > 2.9) & (t < 3.8)) | ((t > 5.2) & (t < 7.0))
            probs = np.where(quiet, 0.05, 0.9).astype(np.float32)
            r |= run_sessions(dump, f"{d}/f.tzf", vad, lang, 4, np.tile(pcm, 3), probs)
            r["tzf"] = np.frombuffer(gzip.compress(open(f"{d}/q.tzf", "rb").read(), 9, mtime=0), np.uint8)
        r["pcm"] = (pcm * 32768).astype(np.int16)
        r["vad"] = probs
        if name == "rnnt":
            r["fbank"] = r["fbank"][:100]
        else:
            del r["fbank"]
        save_file(r, f"{out}/{name}.safetensors", metadata=dict(lang=lang, commit=COMMIT))
        print(name, os.path.getsize(f"{out}/{name}.safetensors"), {k: v.shape for k, v in r.items()}, "eou", r["eou"])


if __name__ == "__main__":
    cmd = dict(build=build, expand=expand, net=net, tiny=tiny)
    cmd["float"] = from_float
    if len(sys.argv) < 2 or sys.argv[1] not in cmd:
        sys.exit(__doc__)
    cmd[sys.argv[1]](*sys.argv[2:])
