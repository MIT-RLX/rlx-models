// Runs the models off the page's main thread. Messages in: {id, op, ...}; out:
// {id, ok, value} or {id, error}, and before that any number of {id, event, ...}.
import init, { Files, Recognizer, Synthesizer } from "../pkg/rlx_speech_web.js";

const ready = init();
ready.catch(() => {}); // told to every call below
let model = null;

// Weights stay in the browser's cache, so a second visit downloads nothing.
async function fetchBytes(url, onBytes) {
  const cache = await globalThis.caches?.open("rlx-speech").catch(() => null);
  let res = await cache?.match(url);
  if (!res) {
    res = await fetch(url);
    if (!res.ok) throw new Error(`${url}: ${res.status}`);
    cache?.put(url, res.clone()).catch(() => {}); // no room: fetch again next time
  }
  const parts = [];
  const reader = res.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    onBytes(value.length);
  }
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of parts) {
    out.set(p, at);
    at += p.length;
  }
  return out;
}

const ops = {
  async load({ name, kind, files, backend }, event) {
    model?.free();
    model = null;
    let got = 0;
    const loaded = await Promise.all(
      Object.entries(files).map(async ([file, url]) => [
        file,
        await fetchBytes(url, (n) => event("bytes", { bytes: (got += n) })),
      ]),
    );
    event("downloaded", { bytes: got });
    const bundle = new Files();
    for (const [file, bytes] of loaded) bundle.add(file, bytes);
    if (kind === "asr") {
      model = new Recognizer(name, bundle, backend);
      return {};
    }
    model = new Synthesizer(name, bundle, backend);
    return { voices: model.voices(), sampleRate: model.sample_rate };
  },
  transcribe: ({ pcm }) => model.transcribe(pcm),
  push: ({ pcm }) => model.push(pcm),
  finish: () => model.finish(),
  speak({ text, voice }, event) {
    model.speak_streaming(text, voice, (pcm) => event("block", { pcm }, [pcm.buffer]));
  },
};

// One at a time, in order: `load` awaits, and a model takes one call at a time.
let queue = Promise.resolve();
onmessage = ({ data }) => {
  queue = queue.then(async () => {
    const event = (event, value, transfer) => postMessage({ id: data.id, event, ...value }, transfer ?? []);
    try {
      await ready;
      postMessage({ id: data.id, ok: true, value: await ops[data.op](data, event) });
    } catch (e) {
      postMessage({ id: data.id, error: e?.message ?? String(e) });
    }
  });
};
