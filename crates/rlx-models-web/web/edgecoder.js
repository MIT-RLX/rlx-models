// edgecoder.html: the same steps as `cargo run -p rlx-deberta --example
// edgecoder`, on the same data (crates/rlx-deberta/examples/edgecoder.json).
// Query: ?model=EdgeCoder-31M, ?backend=webgpu, ?weights=local (read
// /weights/embed/edgecoder-* through serve.py instead of the Hub),
// ?selftest=1 (run everything, POST the result to serve.py's /__result).
const q = new URLSearchParams(location.search);
const $ = (id) => document.getElementById(id);
const DATA_URL = new URL("../../rlx-deberta/examples/edgecoder.json", import.meta.url);
const LOCAL = { "EdgeCoder-Multilingual-61M": "edgecoder-multilingual-61m", "EdgeCoder-31M": "edgecoder-31m" };

// A pool of workers, each with its own copy of the model: wasm runs one
// thread per worker, so a batch split across N of them runs about N times
// faster on the CPU. WebGPU keeps one (the GPU is shared). ?workers=N.
class Pool {
  constructor(n) {
    this.workers = Array.from({ length: n }, () => {
      const w = new Worker(new URL("./edgecoder_worker.js", import.meta.url), { type: "module" });
      // A worker answers in order, so replies resolve its oldest request.
      w.pending = [];
      w.onmessage = ({ data }) => {
        if (data.type === "progress") { $("status").textContent = data.text; return; }
        const p = w.pending.shift();
        if (data.type === "error") p?.reject(new Error(data.text)); else p?.resolve(data);
      };
      return w;
    });
  }
  ask(i, msg) {
    const w = this.workers[i];
    return new Promise((resolve, reject) => { w.pending.push({ resolve, reject }); w.postMessage(msg); });
  }
  // `texts` in length-sorted, contiguous chunks (similar lengths pad least),
  // one per worker; `run(i, texts)` gives a list per text, back in order.
  async map(texts, run) {
    const order = texts.map((t, i) => i).sort((a, b) => texts[a].length - texts[b].length);
    const n = Math.min(this.workers.length, texts.length);
    const chunks = Array.from({ length: n }, (_, k) => order.slice(Math.floor((k * order.length) / n), Math.floor(((k + 1) * order.length) / n)));
    const parts = await Promise.all(chunks.map((c, k) => run(k, c.map((i) => texts[i]))));
    const out = new Array(texts.length);
    chunks.forEach((c, k) => c.forEach((i, j) => (out[i] = parts[k][j])));
    return out;
  }
  terminate() { this.workers.forEach((w) => w.terminate()); }
}
let pool = null;

const data = await (await fetch(DATA_URL)).json();
let info = null, topics = null;

const unit = (v) => { const n = Math.hypot(...v) || 1e-12; return v.map((x) => x / n); };
const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
async function embedOn(k, texts) {
  const flat = (await pool.ask(k, { type: "embed", texts })).vectors;
  return texts.map((_, i) => Array.from(flat.subarray(i * info.dim, (i + 1) * info.dim)));
}
// Several texts across the pool; one (typed) on worker 0, which is warmed.
const embed = (texts) => (texts.length === 1 ? embedOn(0, texts) : pool.map(texts, embedOn));

// Centroids of standardized, unit-length example vectors (as the Rust
// example), from vectors embedded with the queries in one call: each batch
// shape compiles its own graph, which costs far more than running it.
function buildTopics(groups) {
  const names = Object.keys(data.topics);
  const all = groups.flat(), d = info.dim;
  const mean = Array.from({ length: d }, (_, k) => all.reduce((s, v) => s + v[k], 0) / all.length);
  const spread = mean.map((m, k) => Math.sqrt(all.reduce((s, v) => s + (v[k] - m) ** 2, 0) / all.length) + 1e-6);
  const std = (v) => v.map((x, k) => (x - mean[k]) / spread[k]);
  const centroids = groups.map((g) => {
    const u = g.map((v) => unit(std(v)));
    return Array.from({ length: d }, (_, k) => u.reduce((s, v) => s + v[k], 0) / u.length);
  });
  return { names, centroids, std };
}

function nearest(v) {
  const u = unit(topics.std(v));
  const sims = topics.centroids.map((c) => dot(u, c) / (Math.hypot(...c) || 1e-12));
  const best = sims.indexOf(Math.max(...sims));
  return { topic: topics.names[best], sim: sims[best], sims };
}

const classify = async (texts) => (await embed(texts)).map(nearest);

function topicRow(text, r, want) {
  const tr = document.createElement("tr");
  const mark = want === undefined ? "" : r.topic === want ? `<span class="ok">✓</span>` : `<span class="miss">✗ (${want})</span>`;
  tr.innerHTML = `<td>${mark}</td><td><b>${r.topic}</b></td><td><span class="bar" style="width:${Math.max(0, r.sim) * 8}rem"></span> ${r.sim.toFixed(3)}</td><td></td>`;
  tr.lastChild.textContent = text;
  return tr;
}

// Each text's tokens without [CLS] / [SEP], their probabilities, the top one.
async function rtd(texts) {
  const on = async (k, t) => (await pool.ask(k, { type: "rtd", texts: t })).results;
  const results = texts.length === 1 ? await on(0, texts) : await pool.map(texts, on);
  return results.map((r) => {
    const inner = r.probabilities.slice(1, -1), toks = r.tokens.slice(1, -1);
    const top = inner.indexOf(Math.max(...inner));
    return { toks, inner, top, word: toks[top].replace(/^\u2581/, ""), p: inner[top] };
  });
}

function rtdRow(text, r) {
  const tr = document.createElement("tr");
  const td = document.createElement("td");
  r.toks.forEach((t, i) => {
    const s = document.createElement("span");
    const space = t.startsWith("▁");
    s.className = "tok" + (i === r.top ? " top" : "");
    s.style.background = `rgba(198, 40, 40, ${Math.min(1, r.inner[i] * 1.6)})`;
    s.title = r.inner[i].toFixed(3);
    s.textContent = t.replace(/^▁/, "");
    if (space && i > 0) td.append(" ");
    td.append(s);
  });
  tr.append(td);
  const p = document.createElement("td");
  p.textContent = `${r.word} ${r.p.toFixed(2)}`;
  tr.append(p);
  return tr;
}

async function load() {
  const repo = $("model").value;
  // Auto: WebGPU when the browser grants an adapter (fastest here), else the CPU.
  let backend = $("backend").value;
  if (backend === "auto") backend = (await navigator.gpu?.requestAdapter().catch(() => null)) ? "webgpu" : "cpu";
  const base = q.get("weights") === "local"
    ? new URL(`../../../weights/embed/${LOCAL[repo]}`, location.href).href
    : `https://huggingface.co/knowledgator/${repo}/resolve/main`;
  $("classify").disabled = $("rtd").disabled = true;
  $("topics").replaceChildren(); $("rtdout").replaceChildren();
  const cores = navigator.hardwareConcurrency || 2;
  const n = backend === "webgpu" ? 1 : Math.max(1, Number(q.get("workers")) || Math.min(4, cores - 1));
  pool?.terminate();
  pool = new Pool(n);
  const t0 = performance.now();
  // Worker 0 downloads once; every worker then builds its model from a copy
  // of the bytes, all at the same time (the last one takes the originals).
  const { names, bytes } = await pool.ask(0, { type: "fetch", base });
  const loads = pool.workers.map((w, k) => {
    const last = k === n - 1;
    const copy = last ? bytes : bytes.map((b) => b.slice());
    const msg = { type: "load", names, bytes: copy, backend };
    return new Promise((resolve, reject) => { w.pending.push({ resolve, reject }); w.postMessage(msg, copy.map((b) => b.buffer)); });
  });
  info = (await Promise.all(loads))[0];
  const loadMs = performance.now() - t0;
  const multilingual = info.vocab > 200000;
  $("status").textContent = `${repo}: ${info.layers} layers, hidden ${info.dim}, vocab ${info.vocab} on ${backend} (${n} worker${n > 1 ? "s" : ""}) — ${info.mb.toFixed(0)} MB loaded in ${(loadMs / 1000).toFixed(1)} s`;

  const t1 = performance.now();
  const queries = data.queries.filter((x) => multilingual || !x.multilingual);
  const groups = Object.values(data.topics);
  const vecs = await embed([...groups.flat(), ...queries.map((x) => x.text)]);
  let at = 0;
  topics = buildTopics(groups.map((g) => vecs.slice(at, (at += g.length))));
  const results = vecs.slice(at).map(nearest);
  queries.forEach((x, i) => $("topics").append(topicRow(x.text, results[i], x.topic)));
  const right = results.filter((r, i) => r.topic === queries[i].topic).length;
  $("status").textContent += ` · topics ${right}/${queries.length} right`;

  let replaced = [];
  if (info.rtd) {
    replaced = await rtd(data.replaced);
    replaced.forEach((r, i) => $("rtdout").append(rtdRow(data.replaced[i], r)));
    $("rtd").disabled = false;
  } else {
    $("rtdnote").textContent = "EdgeCoder-31M ships no replaced-token-detection head: load the 61M for this part.";
  }
  $("classify").disabled = false;
  const runMs = performance.now() - t1;
  // One typed sentence is a new batch shape: compile it now, in the worker,
  // while the page is being read (sentences up to 16 and 32 tokens).
  const shapes = [[false, 1, 16], [false, 1, 32], ...(info.rtd ? [[true, 1, 16], [true, 1, 32]] : [])];
  const warmed = pool.ask(0, { type: "warm", shapes });
  const t2 = performance.now();
  await warmed;
  const warmMs = performance.now() - t2;
  // A sentence after the warm-up, as a user's would run.
  const t3 = performance.now();
  await classify([queries[0].text]);
  const typedMs = performance.now() - t3;
  return {
    model: repo, backend, workers: n, right, total: queries.length, load_ms: Math.round(loadMs), run_ms: Math.round(runMs),
    warm_ms: Math.round(warmMs), typed_ms: Math.round(typedMs), mb: +info.mb.toFixed(1),
    topics: results.map((r) => r.topic), sims: results.map((r) => +r.sim.toFixed(4)),
    rtd: replaced.map((r) => [r.word, +r.p.toFixed(4)]),
  };
}

$("load").onclick = () => load().catch((e) => ($("status").textContent = String(e.message ?? e)));
$("classify").onclick = async () => {
  const text = $("query").value.trim();
  if (text) $("topics").prepend(topicRow(text, (await classify([text]))[0]));
};
$("rtd").onclick = async () => {
  const text = $("rtdtext").value.trim();
  if (text) $("rtdout").prepend(rtdRow(text, (await rtd([text]))[0]));
};
if (q.get("model")) $("model").value = q.get("model");
if (q.get("backend")) $("backend").value = q.get("backend");

if (q.get("selftest")) {
  try {
    const r = await load();
    await fetch("/__result", { method: "POST", body: JSON.stringify({ ok: true, ...r, ua: navigator.userAgent }) });
  } catch (e) {
    await fetch("/__result", { method: "POST", body: JSON.stringify({ ok: false, error: String(e?.message ?? e) }) });
  }
}
