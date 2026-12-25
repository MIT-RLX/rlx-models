// The models as promises, for a page: `await load(name)`, then `call`. One worker each.
import { MODELS } from "./models.js";

export class Speech {
  #worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
  #calls = new Map();
  #next = 0;

  constructor() {
    this.#worker.onmessage = ({ data }) => {
      const c = this.#calls.get(data.id);
      if (data.event) return c?.onEvent?.(data);
      this.#calls.delete(data.id);
      if (data.error !== undefined) c?.reject(new Error(data.error));
      else c?.resolve(data.value);
    };
    this.#worker.onerror = (e) => {
      for (const c of this.#calls.values()) c.reject(new Error(e.message || "the worker failed"));
      this.#calls.clear();
    };
  }

  call(op, args = {}, onEvent, transfer = []) {
    const id = this.#next++;
    return new Promise((resolve, reject) => {
      this.#calls.set(id, { resolve, reject, onEvent });
      this.#worker.postMessage({ id, op, ...args }, transfer);
    });
  }

  /** `onBytes(n, done)` while downloading, `done` once the model is being built. Resolves to {voices, sampleRate} for a synthesizer. */
  load(name, onBytes, { files = MODELS[name].files, backend } = {}) {
    const args = { name, kind: MODELS[name].kind, files, backend };
    return this.call("load", args, (e) => onBytes?.(e.bytes, e.event === "downloaded"));
  }

  close() {
    this.#worker.terminate();
  }
}

/** Any audio file the browser can decode, as 16 kHz mono. */
export async function decode16k(buffer) {
  const audio = await new OfflineAudioContext(1, 1, 16000).decodeAudioData(buffer);
  if (audio.numberOfChannels === 1) return audio.getChannelData(0);
  const off = new OfflineAudioContext(1, audio.length, 16000);
  const src = off.createBufferSource();
  src.buffer = audio;
  src.connect(off.destination);
  src.start();
  return (await off.startRendering()).getChannelData(0);
}

/** The microphone as 16 kHz mono blocks of 80 ms. Returns a function that stops it and
 * resolves when `onBlock` has had the last, shorter one. */
export async function microphone(onBlock) {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
  });
  let ctx, url;
  const release = () => {
    for (const t of stream.getTracks()) t.stop();
    ctx?.close();
  };
  const code = `registerProcessor("mic", class extends AudioWorkletProcessor {
    buf = new Float32Array(1280); n = 0;
    constructor() {
      super();
      this.port.onmessage = () => { this.port.postMessage(this.buf.slice(0, this.n)); this.port.postMessage(null); this.n = 0; };
    }
    process([[x]]) {
      for (const v of x ?? []) {
        this.buf[this.n++] = v;
        if (this.n === 1280) { this.port.postMessage(this.buf); this.buf = new Float32Array(1280); this.n = 0; }
      }
      return true;
    }
  });`;
  try {
    ctx = new AudioContext({ sampleRate: 16000 });
    url = URL.createObjectURL(new Blob([code], { type: "text/javascript" }));
    await ctx.audioWorklet.addModule(url);
    const node = new AudioWorkletNode(ctx, "mic", { numberOfOutputs: 0 });
    let ended;
    node.port.onmessage = ({ data }) => (data ? data.length && onBlock(data) : ended?.());
    ctx.createMediaStreamSource(stream).connect(node);
    return async () => {
      await new Promise((resolve) => {
        ended = resolve;
        node.port.postMessage("end");
        setTimeout(resolve, 500); // a suspended context may not answer
      });
      node.port.onmessage = null;
      release();
    };
  } catch (e) {
    release();
    throw e;
  } finally {
    if (url) URL.revokeObjectURL(url);
  }
}

/** Plays blocks one after the other as they arrive. */
export class Player {
  #ctx;
  #at = 0;
  #sources = new Set();
  #waiting = [];

  constructor(sampleRate) {
    this.#ctx = new AudioContext({ sampleRate });
    this.#ctx.resume();
  }

  play(pcm) {
    const buf = this.#ctx.createBuffer(1, pcm.length, this.#ctx.sampleRate);
    buf.copyToChannel(pcm, 0);
    const src = this.#ctx.createBufferSource();
    src.buffer = buf;
    src.connect(this.#ctx.destination);
    // A little ahead of now after a gap, or the start of the block is cut off.
    this.#at = Math.max(this.#at, this.#ctx.currentTime + 0.05);
    src.start(this.#at);
    this.#at += buf.duration;
    this.#sources.add(src);
    src.onended = () => {
      this.#sources.delete(src);
      if (!this.#sources.size) this.#silent();
    };
  }

  #silent() {
    for (const resolve of this.#waiting.splice(0)) resolve();
  }

  /** Resolves when all that was given has been played, or on `close`. */
  done() {
    return new Promise((resolve) => (this.#sources.size ? this.#waiting.push(resolve) : resolve()));
  }

  close() {
    for (const s of this.#sources) s.stop();
    this.#sources.clear();
    this.#ctx.close();
    this.#silent();
  }
}
