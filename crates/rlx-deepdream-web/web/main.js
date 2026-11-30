// The page: controls, image input, drawing frames from the worker.
// `?selftest=1[&backend=cpu|webgpu]` runs the fixed self-test dream instead and
// POSTs the report to /__result (see `just deepdream-web-selftest`).
// `&source=hf|server` or `&weights=URL` picks the checkpoint for both.
// `?bench=1[&backend=…][&layers=…]` loads, dreams the test card with the
// page's settings, and POSTs the time and the canvas as a PNG data URL.

import { MODELS, files, presets } from "./models.js";

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
// `?model=ID` picks the network (see models.js), `&source=hub|server` where
// its files come from, `&weights=URL` overrides the weights file.
const modelId = () => $("model").value;
const modelFiles = () => {
  const f = files(modelId(), $("source").value);
  if (params.get("weights")) f.weights = params.get("weights");
  return f;
};
const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });

const canvas = $("canvas");
const ctx = canvas.getContext("2d");
const scratch = document.createElement("canvas"); // one frame at octave size
let source = null; // ImageData of the input, at its dream size
let loaded = false;
let dreaming = false;
let loadedMB = 0; // wasm memory right after loading the model
let described = null; // the loaded model: {family, layers: [{name, channels}], default}

// ── status ──────────────────────────────────────────────────────────────────
function status(text, err = false) {
  $("status").textContent = text;
  $("status").classList.toggle("err", err);
}
function sync() {
  $("dream").disabled = !loaded || dreaming || !source;
  $("stop").disabled = !dreaming;
  $("load").disabled = $("pick").disabled = dreaming;
  $("save").disabled = dreaming || !source;
}
for (const id of ["octaves", "steps", "step", "maxSize"]) {
  const input = $(id);
  const out = input.nextElementSibling;
  const show = () => (out.value = input.value);
  input.addEventListener("input", show);
  show();
}
$("maxSize").addEventListener("change", () => source && setSource(sourceCanvas));

// ── images ──────────────────────────────────────────────────────────────────
let sourceCanvas = null; // the input at full size; `source` is it scaled to maxSize

function setSource(img) {
  sourceCanvas = img;
  const max = Number($("maxSize").value);
  const f = Math.min(1, max / Math.max(img.width, img.height));
  const w = Math.max(16, Math.round(img.width * f));
  const h = Math.max(16, Math.round(img.height * f));
  canvas.width = w;
  canvas.height = h;
  ctx.drawImage(img, 0, 0, w, h);
  source = ctx.getImageData(0, 0, w, h);
  $("bar").value = 0;
  sync();
}

function testCard(w = 640, h = 480) {
  const c = Object.assign(document.createElement("canvas"), { width: w, height: h });
  const g = c.getContext("2d");
  const sky = g.createLinearGradient(0, 0, 0, h);
  sky.addColorStop(0, "#6fa8dc");
  sky.addColorStop(0.6, "#f6d7a7");
  sky.addColorStop(1, "#3c6e47");
  g.fillStyle = sky;
  g.fillRect(0, 0, w, h);
  g.fillStyle = "#f4b942";
  g.beginPath();
  g.arc(w * 0.72, h * 0.3, h * 0.12, 0, Math.PI * 2);
  g.fill();
  for (let i = 0; i < 7; i++) {
    g.fillStyle = `hsl(${120 + i * 9}, 35%, ${22 + i * 3}%)`;
    g.beginPath();
    g.ellipse(w * (i / 6), h * 0.95, w * 0.18, h * (0.25 + 0.05 * (i % 3)), 0, 0, Math.PI * 2);
    g.fill();
  }
  return c;
}

function noise(w = 512, h = 512) {
  // Coarse random grid, smoothed by upscaling: pixel noise makes the dream
  // lock onto speckle.
  const small = Object.assign(document.createElement("canvas"), { width: 24, height: 24 });
  const s = small.getContext("2d");
  const d = s.createImageData(24, 24);
  for (let i = 0; i < d.data.length; i += 4) {
    for (let c = 0; c < 3; c++) d.data[i + c] = 128 + (Math.random() - 0.5) * 30;
    d.data[i + 3] = 255;
  }
  s.putImageData(d, 0, 0);
  const c = Object.assign(document.createElement("canvas"), { width: w, height: h });
  const g = c.getContext("2d");
  g.imageSmoothingQuality = "high";
  g.drawImage(small, 0, 0, w, h);
  return c;
}

async function openFile(file) {
  if (!file?.type.startsWith("image/")) return;
  setSource(await createImageBitmap(file));
  status(`${file.name}: ${source.width}×${source.height}`);
}

$("open").onclick = () => $("imgFile").click();
$("imgFile").onchange = (e) => openFile(e.target.files[0]);
$("card").onclick = () => setSource(testCard());
$("noise").onclick = () => setSource(noise());
$("again").onclick = () => {
  // Dream on what is on screen now.
  const c = Object.assign(document.createElement("canvas"), { width: canvas.width, height: canvas.height });
  c.getContext("2d").drawImage(canvas, 0, 0);
  setSource(c);
};
const drop = $("drop");
drop.addEventListener("dragover", (e) => (e.preventDefault(), drop.classList.add("over")));
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (e) => {
  e.preventDefault();
  drop.classList.remove("over");
  openFile(e.dataTransfer.files[0]);
});

// ── layers ──────────────────────────────────────────────────────────────────
function fillPresets(list) {
  const sel = $("preset");
  sel.replaceChildren(
    ...list.map(([label, value]) => Object.assign(document.createElement("option"), { value, textContent: `${label} — ${value}` })),
    Object.assign(document.createElement("option"), { value: "", textContent: "Custom…" }),
  );
}
$("preset").onchange = () => {
  if ($("preset").value) $("layers").value = $("preset").value;
  else $("layers").focus();
};
$("layers").oninput = () => ($("preset").value = [...$("preset").options].some((o) => o.value === $("layers").value) ? $("layers").value : "");
$("random").onclick = () => {
  if (!described) return;
  const want = $("layers").value.split(",")[0].split(/[:*]/)[0].trim() || described.default;
  const layer = described.layers.find((l) => l.name === want) ?? described.layers.at(-1);
  $("layers").value = `${layer.name}:${Math.floor(Math.random() * layer.channels)}`;
  $("preset").value = "";
};

// ── model ───────────────────────────────────────────────────────────────────
for (const [id, m] of Object.entries(MODELS)) {
  $("model").append(Object.assign(document.createElement("option"), { value: id, textContent: `${m.label} — ${m.size}` }));
}
if (params.get("model") in MODELS) $("model").value = params.get("model");
if (params.get("source") in { hub: 1, server: 1 }) $("source").value = params.get("source");

function load(extra) {
  loaded = false;
  described = null;
  sync();
  status(`loading ${MODELS[modelId()].label} on ${$("backend").value}…`);
  worker.postMessage({ type: "load", backend: $("backend").value, ...extra });
}

// On a static host there is no /weights/: offer "This server" only when it
// has the selected model's file.
async function probeServer() {
  const url = files(modelId(), "server").weights;
  const ok = await fetch(url, { method: "HEAD" }).then((r) => r.ok).catch(() => false);
  const opt = $("source").querySelector('option[value="server"]');
  opt.disabled = !ok;
  opt.textContent = ok ? "This server" : "This server (not available)";
  if (!ok && $("source").value === "server") $("source").value = "hub";
}
function showModel() {
  const m = MODELS[modelId()];
  $("sourceHint").innerHTML =
    ($("source").value === "server"
      ? `Reads <code>${files(modelId(), "server").weights}</code> from this server (<code>just fetch-deepdream-models</code>).`
      : m.about) + " Or pick the weights file (plus config.json and preprocessor_config.json for a ViT).";
  $("load").textContent = `Load ${m.label}`;
}
$("model").onchange = async () => {
  await probeServer();
  showModel();
  if (loaded) $("load").click();
};
$("source").onchange = showModel;
probeServer().then(showModel);
showModel();
$("load").onclick = () => load({ files: modelFiles() });
$("pick").onclick = () => $("pthFile").click();
$("pthFile").onchange = async (e) => {
  const picked = [...e.target.files];
  const weights = picked.find((f) => !f.name.endsWith(".json"));
  if (!weights) return status("pick a .safetensors / .pth weights file", true);
  const text = async (name) => picked.find((f) => f.name === name)?.text();
  load({
    bytes: new Uint8Array(await weights.arrayBuffer()),
    config: await text("config.json"),
    preprocessor: await text("preprocessor_config.json"),
  });
};
$("backend").onchange = () => loaded && $("load").click();

// ── dreaming ────────────────────────────────────────────────────────────────
function options() {
  return {
    layers: $("layers").value,
    octaves: Number($("octaves").value),
    steps: Number($("steps").value),
    step: Number($("step").value),
    maxSize: 0, // `source` is already at its dream size
    seed: Math.floor(Math.random() * 2 ** 31),
    ...(params.has("tile") ? { tile: Number(params.get("tile")) } : {}),
  };
}

function dream() {
  dreaming = true;
  sync();
  status("compiling…");
  const rgba = new Uint8Array(source.data.buffer.slice(0));
  worker.postMessage({ type: "dream", rgba, width: source.width, height: source.height, options: options() }, [rgba.buffer]);
}
$("dream").onclick = dream;
$("stop").onclick = () => worker.postMessage({ type: "stop" });
$("save").onclick = () => {
  const a = document.createElement("a");
  a.download = `deepdream-${$("layers").value.replace(/[^a-z0-9]+/gi, "_")}.png`;
  a.href = canvas.toDataURL("image/png");
  a.click();
};

function draw(msg) {
  // A frame is at its octave's size; draw it scaled to the canvas.
  scratch.width = msg.width;
  scratch.height = msg.height;
  scratch.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(msg.rgba.buffer), msg.width, msg.height), 0, 0);
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(scratch, 0, 0, canvas.width, canvas.height);
}

let selftestReport = null;
worker.onmessage = ({ data: msg }) => {
  if (msg.type === "progress") status(msg.text);
  else if (msg.type === "ready") {
    loaded = true;
    described = msg.describe;
    const list = presets(modelId(), described);
    fillPresets(list);
    if (!params.has("layers") || !params.has("bench")) {
      const keep = described.layers.some((l) => l.name === $("layers").value.split(/[:*,]/)[0]);
      if (!keep) $("layers").value = list.find(([, v]) => v === described.default)?.[1] ?? list[0][1];
    }
    $("preset").value = $("layers").value;
    status(`${MODELS[modelId()].label} (${described.family}, ${described.layers.length} layers) ready on ${msg.backend} · wasm memory ${msg.wasmMB.toFixed(0)} MB. Pick an image and press Dream.`);
    loadedMB = msg.wasmMB;
    if (selftestReport) runSelftest();
    // Not `$("dream").click()`: the button is still disabled here.
    if (params.has("bench")) dream();
  } else if (msg.type === "frame" || msg.type === "done") {
    draw(msg);
    const i = msg.info;
    $("bar").max = i.total;
    $("bar").value = i.progress;
    status(`octave ${i.octave + 1}/${i.octaves} · step ${i.step + 1} · ${i.width}×${i.height} · objective ${i.objective.toFixed(3)} · ${i.seconds.toFixed(1)} s`);
    if (selftestReport) selftestReport.objectives.push(i.objective);
    if (msg.type === "done") {
      dreaming = false;
      status(`done in ${i.seconds.toFixed(1)} s · objective ${i.objective.toFixed(3)} · wasm memory ${i.wasmMB.toFixed(0)} MB`);
      if (selftestReport) finishSelftest(msg);
      if (params.has("bench")) {
        post({ backend: $("backend").value, model: modelId(), layers: $("layers").value, seconds: i.seconds, width: canvas.width, height: canvas.height, loadedMB, wasmMB: i.wasmMB, png: canvas.toDataURL("image/png") });
      }
    }
  } else if (msg.type === "gradient") {
    if (selftestReport) {
      selftestReport.gradient = Array.from(msg.gradient);
      selftestReport.next();
    }
  } else if (msg.type === "stopped") {
    dreaming = false;
    status("stopped");
  } else if (msg.type === "error") {
    dreaming = false;
    status(msg.text, true);
    if (selftestReport) post({ ...selftestReport, error: msg.text });
    if (params.has("bench")) post({ error: msg.text });
  }
  sync();
};
// A wasm trap or an out-of-memory kills the worker without a message.
worker.onerror = (e) => {
  dreaming = false;
  const text = `worker crashed: ${e.message || "unknown error"} — try a smaller Max size, or reload`;
  status(text, true);
  if (selftestReport || params.has("bench")) post({ error: text });
  sync();
};

// ── self-test ───────────────────────────────────────────────────────────────
// Same input and options as `examples/selftest_native.rs` (which takes the
// model's `selftest` objectives from the script).
const SELFTEST = () => ({ layers: MODELS[modelId()].selftest, octaves: 2, steps: 3, maxSize: 0 });

// First the gradient of one fixed input (compared tightly), then a whole
// short dream (compared loosely: ascent amplifies rounding step by step).
async function runSelftest() {
  const { default: init, testCard } = await import("./pkg/rlx_deepdream_web.js");
  await init();
  const card = () => testCard(160, 120);
  const g = card();
  worker.postMessage({ type: "gradient", rgba: g, width: 160, height: 120, layers: SELFTEST().layers }, [g.buffer]);
  selftestReport.next = () => {
    const rgba = card();
    dreaming = true;
    worker.postMessage({ type: "dream", rgba, width: 160, height: 120, options: SELFTEST() }, [rgba.buffer]);
  };
}
function finishSelftest(msg) {
  delete selftestReport.next;
  const frame = Array.from(msg.rgba);
  const mean = frame.reduce((a, b) => a + b, 0) / frame.length;
  post({ ...selftestReport, frameMean: mean, frame, seconds: msg.info.seconds });
}
function post(report) {
  fetch("/__result", { method: "POST", body: JSON.stringify(report) });
}

if (params.has("selftest")) {
  const backend = params.get("backend") ?? "cpu";
  $("backend").value = backend;
  selftestReport = { backend, model: modelId(), objectives: [], userAgent: navigator.userAgent };
  probeServer().then(() => load({ files: modelFiles() }));
} else {
  setSource(testCard());
  if (!navigator.gpu) $("backend").value = "cpu";
  if (params.has("bench")) {
    if (params.get("backend")) $("backend").value = params.get("backend");
    if (params.get("layers")) $("layers").value = params.get("layers");
    if (params.get("maxSize")) {
      $("maxSize").value = params.get("maxSize");
      setSource(testCard());
    }
    probeServer().then(() => load({ files: modelFiles() }));
  }
}
