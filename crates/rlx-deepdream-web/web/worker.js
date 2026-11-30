// Runs DeepDream off the main thread. Messages in:
//   {type: "load", backend, files: {weights, config?, preprocessor?, visionOnly?}}
//   {type: "load", backend, bytes, config?, preprocessor?}   (picked files)
//   {type: "dream", rgba, width, height, options}
//   {type: "gradient", rgba, width, height, layers}   [objective, ∂/∂image…]
//   {type: "stop"}
// Messages out: {type: "progress" | "ready" | "frame" | "done" | "error", …}
import init, { DeepDream, init_webgpu, wasmMemoryBytes } from "./pkg/rlx_deepdream_web.js";

const ready = init();
let model = null;
let running = 0; // id of the dream in flight; "stop" bumps it

// Remote checkpoints are kept in Cache Storage: downloaded once, not per visit.
const CACHE = "rlx-deepdream-weights-v1";
const MB = (n) => (n / 2 ** 20).toFixed(1);

async function cached(key, url, fetcher) {
  const remote = new URL(url, location.href).origin !== location.origin;
  const cache = remote && self.caches ? await caches.open(CACHE).catch(() => null) : null;
  const hit = await cache?.match(key);
  if (hit) {
    postMessage({ type: "progress", text: "weights from the browser cache" });
    return new Uint8Array(await hit.arrayBuffer());
  }
  const bytes = await fetcher(url);
  await cache?.put(key, new Response(bytes)).catch(() => {});
  return bytes;
}

const fetchBytes = (url) => cached(url, url, download);

async function fetchText(url) {
  if (!url) return undefined;
  const res = await fetch(url).catch(() => null);
  return res?.ok ? res.text() : undefined;
}

async function range(url, start, end) {
  const res = await fetch(url, { headers: { Range: `bytes=${start}-${end}` } });
  if (res.status !== 206) throw new Error(`${url}: the host ignored the byte range (HTTP ${res.status})`);
  return new Uint8Array(await res.arrayBuffer());
}

// Tensors an image backbone never reads (text tower, heads, poolers).
const DROP = ["text_model.", "logit_", "vision_model.head.", "vision_model.post_layernorm",
              "classifier.", "pooler.", "visual_projection", "text_projection", "head."];

/** The checkpoint's image tower only: the safetensors header by one range
 *  request, then the kept tensors (contiguous runs merged), rebuilt into a
 *  compact safetensors file. SigLIP 2 base: 327 MB of 1.4 GB. */
async function fetchVisionOnly(url) {
  const n = Number(new DataView((await range(url, 0, 7)).buffer).getBigUint64(0, true));
  const header = JSON.parse(new TextDecoder().decode(await range(url, 8, 7 + n)));
  delete header.__metadata__;
  const keep = Object.keys(header)
    .filter((k) => !DROP.some((p) => k.startsWith(p)))
    .sort((a, b) => header[a].data_offsets[0] - header[b].data_offsets[0]);
  const total = keep.reduce((s, k) => s + header[k].data_offsets[1] - header[k].data_offsets[0], 0);
  const out = {};
  const blobs = [];
  let off = 0;
  let got = 0;
  for (let i = 0; i < keep.length; ) {
    let j = i;
    const a = header[keep[i]].data_offsets[0];
    let b = header[keep[i]].data_offsets[1];
    while (j + 1 < keep.length && header[keep[j + 1]].data_offsets[0] === b) b = header[keep[++j]].data_offsets[1];
    const data = await range(url, 8 + n + a, 8 + n + b - 1);
    for (const k of keep.slice(i, j + 1)) {
      const [s, e] = header[k].data_offsets;
      blobs.push(data.subarray(s - a, e - a));
      out[k] = { dtype: header[k].dtype, shape: header[k].shape, data_offsets: [off, off + e - s] };
      off += e - s;
    }
    got += b - a;
    postMessage({ type: "progress", text: `image tower ${MB(got)} / ${MB(total)} MB (${keep.length} of ${Object.keys(header).length} tensors)` });
    i = j + 1;
  }
  let h = new TextEncoder().encode(JSON.stringify(out));
  const pad = (8 - (h.length % 8)) % 8;
  if (pad) h = new Uint8Array([...h, ...new Array(pad).fill(32)]);
  const file = new Uint8Array(8 + h.length + off);
  new DataView(file.buffer).setBigUint64(0, BigInt(h.length), true);
  file.set(h, 8);
  let p = 8 + h.length;
  for (const blob of blobs) {
    file.set(blob, p);
    p += blob.length;
  }
  return file;
}

async function download(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const total = Number(res.headers.get("content-length")) || 0;
  if (!total) return new Uint8Array(await res.arrayBuffer());
  const out = new Uint8Array(total);
  const reader = res.body.getReader();
  for (let off = 0; ; ) {
    const { done, value } = await reader.read();
    if (done) break;
    out.set(value, off);
    off += value.length;
    postMessage({ type: "progress", text: `weights ${MB(off)} / ${MB(total)} MB` });
  }
  return out;
}

function postFrame(type, info) {
  const rgba = model.frame();
  postMessage(
    { type, info, rgba, width: model.frameWidth(), height: model.frameHeight() },
    [rgba.buffer],
  );
}

onmessage = async ({ data: msg }) => {
  try {
    await ready;
    if (msg.type === "load") {
      running++;
      model?.free();
      model = null;
      if (msg.backend === "webgpu" && !(await init_webgpu())) {
        throw new Error("no WebGPU adapter in this browser");
      }
      let bytes = msg.bytes;
      let config = msg.config;
      let preprocessor = msg.preprocessor;
      if (!bytes) {
        const f = msg.files;
        [config, preprocessor] = await Promise.all([fetchText(f.config), fetchText(f.preprocessor)]);
        bytes = f.visionOnly
          ? await cached(`${f.weights}#vision`, f.weights, fetchVisionOnly)
          : await fetchBytes(f.weights);
      }
      postMessage({ type: "progress", text: "reading the checkpoint…" });
      model = new DeepDream(bytes, msg.backend, config, preprocessor);
      postMessage({
        type: "ready",
        describe: JSON.parse(model.describe()),
        backend: msg.backend,
        wasmMB: wasmMemoryBytes() / 2 ** 20,
      });
    } else if (msg.type === "dream") {
      if (!model) throw new Error("load the model first");
      const id = ++running;
      model.start(msg.rgba, msg.width, msg.height, JSON.stringify(msg.options));
      const t0 = performance.now();
      for (;;) {
        const info = JSON.parse(await model.stepAsync());
        info.seconds = (performance.now() - t0) / 1000;
        info.wasmMB = wasmMemoryBytes() / 2 ** 20;
        postFrame(info.done ? "done" : "frame", info);
        if (info.done) break;
        // Let a "stop" message in between steps.
        await new Promise((r) => setTimeout(r, 0));
        if (id !== running) {
          postMessage({ type: "stopped" });
          break;
        }
      }
    } else if (msg.type === "gradient") {
      if (!model) throw new Error("load the model first");
      const g = await model.gradientAsync(msg.rgba, msg.width, msg.height, msg.layers);
      postMessage({ type: "gradient", gradient: g }, [g.buffer]);
    } else if (msg.type === "stop") {
      running++;
    }
  } catch (e) {
    postMessage({ type: "error", text: String(e?.message ?? e) });
  }
};
