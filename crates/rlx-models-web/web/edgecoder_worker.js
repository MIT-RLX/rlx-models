// EdgeCoder (rlx-deberta) in a Web Worker for edgecoder.html.
//   {type: "fetch", base}           → {type: "fetched", names, bytes}  (the checkpoint's files)
//   {type: "load", names, bytes, backend} → {type: "loaded", dim, layers, vocab, rtd, mb}
//   {type: "embed", texts}          → {type: "embedded", vectors: Float32Array}
//   {type: "rtd", texts}            → {type: "rtd", results: [{tokens, probabilities}]}
//   {type: "warm", shapes}          → {type: "warmed"}   shapes: [[rtd, sequences, tokens]]
// `base`: a checkpoint URL prefix (the Hugging Face Hub's `…/resolve/main`,
// or `/weights/embed/<dir>` from serve.py).
//
// model.safetensors is read by HTTP Range: its header, then only the tensors
// a DeBERTa model reads, in 8 MB pieces over several connections. The 61M
// file is 284 MB, 159 MB of it the ELECTRA generator nothing here uses. The
// trimmed file is kept in Cache Storage, so a reload downloads nothing.
import init, { Files, DebertaEncoder, init_webgpu } from "./pkg/rlx_models_web.js";

const ready = init();
const CACHE = "rlx-edgecoder-v2";
// Pre-training parts of a checkpoint no DeBERTa head reads.
const UNUSED = ["generator.", "window_", "discriminator_predictions."];
const PIECE = 8 << 20, CONNECTIONS = 6;
let model = null;

const progress = (text) => self.postMessage({ type: "progress", text });
const cacheOpen = () => (self.caches ? caches.open(CACHE).catch(() => null) : Promise.resolve(null));

async function range(url, start, end) {
  const res = await fetch(url, { headers: { Range: `bytes=${start}-${end - 1}` } });
  if (res.status !== 206) return null; // no Range support
  return new Uint8Array(await res.arrayBuffer());
}

async function whole(url, label) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const total = Number(res.headers.get("content-length")) || 0;
  const reader = res.body.getReader();
  const parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    got += value.length;
    progress(`${label}: ${(got / 1e6).toFixed(1)}${total ? ` / ${(total / 1e6).toFixed(1)}` : ""} MB`);
  }
  const out = new Uint8Array(got);
  let at = 0;
  for (const p of parts) { out.set(p, at); at += p.length; }
  return out;
}

// A safetensors file of just the tensors kept, fetched by range; null when
// the server ignores Range.
async function trimmedSafetensors(url) {
  const head = await range(url, 0, 8);
  if (!head) return null;
  const n = Number(new DataView(head.buffer).getBigUint64(0, true));
  const header = JSON.parse(new TextDecoder().decode(await range(url, 8, 8 + n)));
  const meta = header.__metadata__;
  delete header.__metadata__;
  const kept = Object.entries(header)
    .filter(([name]) => !UNUSED.some((p) => name.startsWith(p)))
    .sort((a, b) => a[1].data_offsets[0] - b[1].data_offsets[0]);
  // Contiguous spans of the data section, then 8 MB pieces of them.
  const spans = [];
  for (const [, t] of kept) {
    const [a, b] = t.data_offsets, last = spans[spans.length - 1];
    if (last && a <= last[1] + (1 << 16)) last[1] = Math.max(last[1], b); else spans.push([a, b]);
  }
  const pieces = spans.flatMap(([a, b]) => Array.from({ length: Math.ceil((b - a) / PIECE) }, (_, i) => [a + i * PIECE, Math.min(b, a + (i + 1) * PIECE)]));
  const total = pieces.reduce((s, [a, b]) => s + b - a, 0);
  const got = new Map();
  let done = 0, next = 0;
  await Promise.all(Array.from({ length: CONNECTIONS }, async () => {
    while (next < pieces.length) {
      const [a, b] = pieces[next++];
      const bytes = await range(url, 8 + n + a, 8 + n + b);
      if (!bytes) throw new Error(`${url}: a range request was refused`);
      got.set(a, bytes);
      done += bytes.length;
      progress(`model.safetensors: ${(done / 1e6).toFixed(1)} / ${(total / 1e6).toFixed(1)} MB (of ${((8 + n + Object.values(header).reduce((m, t) => Math.max(m, t.data_offsets[1]), 0)) / 1e6).toFixed(0)} MB in the file)`);
    }
  }));
  // Reassemble: the kept tensors back to back under a new header.
  const out = {};
  let at = 0;
  for (const [name, t] of kept) {
    const len = t.data_offsets[1] - t.data_offsets[0];
    out[name] = { ...t, data_offsets: [at, at + len] };
    at += len;
  }
  if (meta) out.__metadata__ = meta;
  let json = JSON.stringify(out);
  json += " ".repeat((8 - (json.length % 8)) % 8);
  const hb = new TextEncoder().encode(json);
  const file = new Uint8Array(8 + hb.length + at);
  new DataView(file.buffer).setBigUint64(0, BigInt(hb.length), true);
  file.set(hb, 8);
  let w = 8 + hb.length;
  for (const [, t] of kept) {
    const [a, b] = t.data_offsets;
    const span = spans.find(([s, e]) => a >= s && b <= e);
    // The piece holding `a`, and on through the following pieces.
    for (let pos = a; pos < b;) {
      const start = span[0] + Math.floor((pos - span[0]) / PIECE) * PIECE;
      const piece = got.get(start);
      const take = Math.min(b, start + piece.length) - pos;
      file.set(piece.subarray(pos - start, pos - start + take), w);
      w += take; pos += take;
    }
  }
  return file;
}

async function fetchFile(base, name) {
  const url = `${base}/${name}`;
  const key = `${url}#trimmed`;
  const cache = url.startsWith("https://") ? await cacheOpen() : null;
  const hit = cache && (await cache.match(key));
  if (hit) return new Uint8Array(await hit.arrayBuffer());
  const bytes = (name === "model.safetensors" && (await trimmedSafetensors(url))) || (await whole(url, name));
  if (cache) await cache.put(key, new Response(bytes)).catch(() => {});
  return bytes;
}

self.onmessage = async ({ data }) => {
  try {
    await ready;
    if (data.type === "fetch") {
      const names = ["config.json", "tokenizer.json", "model.safetensors"];
      const bytes = await Promise.all(names.map((n) => fetchFile(data.base, n)));
      self.postMessage({ type: "fetched", names, bytes }, bytes.map((b) => b.buffer));
    } else if (data.type === "load") {
      if (data.backend === "webgpu" && !(await init_webgpu())) throw new Error("no WebGPU adapter in this browser");
      const files = new Files();
      data.names.forEach((n, i) => files.add(n, data.bytes[i]));
      const mb = data.bytes.reduce((s, b) => s + b.length, 0) / 1e6;
      progress("building the model…");
      model?.free();
      model = new DebertaEncoder(files, data.backend);
      self.postMessage({ type: "loaded", dim: model.dim, layers: model.layers, vocab: model.vocab_size, rtd: model.has_rtd, mb });
    } else if (data.type === "embed") {
      const vectors = await model.embed_async(data.texts);
      self.postMessage({ type: "embedded", vectors }, [vectors.buffer]);
    } else if (data.type === "rtd") {
      self.postMessage({ type: "rtd", results: JSON.parse(await model.replaced_tokens_async(data.texts)) });
    } else if (data.type === "warm") {
      for (const [rtd, sequences, tokens] of data.shapes) model.warm(rtd, sequences, tokens);
      self.postMessage({ type: "warmed" });
    }
  } catch (e) {
    self.postMessage({ type: "error", text: String(e?.message ?? e) });
  }
};
