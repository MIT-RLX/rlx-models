// Run the wasm build under Node:
//   node run.mjs <pkg dir> asr <model> <checkpoint dir> <16 kHz PCM16 wav> [chunk ms]
//   node run.mjs <pkg dir> tts <model> <checkpoint dir> <text> <out.wav> [voice]
// Prints JSON: the text (whole and streamed) or the audio's length, load and run times.
import { createRequire } from "node:module";
import { readFileSync, readdirSync, statSync, writeFileSync } from "node:fs";
import { join, relative, resolve } from "node:path";

const [pkg, task, model, dir, ...rest] = process.argv.slice(2);
const web = createRequire(import.meta.url)(resolve(pkg, "rlx_speech_web.js"));

function loadDir(dir) {
  const files = new web.Files();
  const walk = (d) => {
    for (const e of readdirSync(d)) {
      const p = join(d, e);
      if (e.startsWith(".")) continue;
      if (statSync(p).isDirectory()) walk(p);
      else files.add(relative(dir, p), readFileSync(p));
    }
  };
  walk(dir);
  return files;
}

function readWav(path) {
  const b = readFileSync(path);
  for (let off = 12; off < b.length; ) {
    const id = b.toString("ascii", off, off + 4), len = b.readUInt32LE(off + 4);
    if (id === "fmt " && (b.readUInt16LE(off + 8) !== 1 || b.readUInt16LE(off + 10) !== 1 || b.readUInt32LE(off + 12) !== 16000))
      throw new Error("expected 16 kHz mono PCM16");
    if (id === "data") return Float32Array.from({ length: len / 2 }, (_, i) => b.readInt16LE(off + 8 + 2 * i) / 32768);
    off += 8 + len + (len & 1);
  }
  throw new Error("no data chunk");
}

function writeWav(path, pcm, rate) {
  const b = Buffer.alloc(44 + 2 * pcm.length);
  b.write("RIFF", 0); b.writeUInt32LE(36 + 2 * pcm.length, 4); b.write("WAVEfmt ", 8);
  b.writeUInt32LE(16, 16); b.writeUInt16LE(1, 20); b.writeUInt16LE(1, 22);
  b.writeUInt32LE(rate, 24); b.writeUInt32LE(2 * rate, 28); b.writeUInt16LE(2, 32); b.writeUInt16LE(16, 34);
  b.write("data", 36); b.writeUInt32LE(2 * pcm.length, 40);
  pcm.forEach((v, i) => b.writeInt16LE(Math.round(Math.max(-1, Math.min(1, v)) * 32767), 44 + 2 * i));
  writeFileSync(path, b);
}

const secs = (t) => +((performance.now() - t) / 1e3).toFixed(3);
let t = performance.now();
const files = loadDir(dir);
const out = { model, mb: +(files.size / 1e6).toFixed(1) };
if (task === "asr") {
  const m = new web.Recognizer(model, files);
  out.load_s = secs(t);
  const pcm = readWav(rest[0]), step = 16 * Number(rest[1] ?? 80);
  out.audio_s = pcm.length / 16000;
  t = performance.now(); out.text = m.transcribe(pcm); out.first_s = secs(t);
  t = performance.now(); m.transcribe(pcm); out.again_s = secs(t);
  t = performance.now();
  let slowest = 0, partials = [];
  for (let i = 0; i < pcm.length; i += step) {
    const t1 = performance.now();
    const p = m.push(pcm.slice(i, i + step)).join("|");
    slowest = Math.max(slowest, performance.now() - t1);
    if (p !== partials.at(-1)) partials.push(p);
  }
  out.streamed = m.finish(); out.stream_s = secs(t); out.slowest_push_ms = Math.round(slowest);
  out.partials = partials.length;
} else {
  const m = new web.Synthesizer(model, files);
  out.load_s = secs(t); out.voices = m.voices();
  const [text, wav, voice] = rest;
  for (const k of ["first", "again"]) {
    t = performance.now();
    let n = 0; const blocks = [];
    m.speak_streaming(text, voice, (b) => { if (!n) out[k + "_audio_s"] = secs(t); n += b.length; blocks.push(b); });
    out[k + "_s"] = secs(t); out.audio_s = n / m.sample_rate; out.blocks = blocks.length;
    if (k === "again") { const pcm = new Float32Array(n); let o = 0; for (const b of blocks) { pcm.set(b, o); o += b.length; } writeWav(wav, pcm, m.sample_rate); }
  }
}
out.realtime = +(out.audio_s / out.again_s).toFixed(2);
out.memory_mb = +(process.memoryUsage().rss / 1e6).toFixed(0);
console.log(JSON.stringify(out, null, 1));
