// Run every model in real browsers, through the same worker as the page.
//   npm i playwright && npx playwright install chromium firefox webkit
//   node selftest.mjs <weights dir with one folder a model> <16 kHz speech.wav> [chromium|firefox|webkit ...]
// Prints one JSON line a model and browser; fails if a model does. Weights come from
// the folder, not the hub, under the names in models.js.
import { createServer } from "node:http";
import { existsSync, readFileSync } from "node:fs";
import { extname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { createRequire } from "node:module";
import { MODELS } from "./models.js";

const pw = createRequire(join(process.cwd(), "x.js"))("playwright");
const [weights, wav, ...names] = process.argv.slice(2);
const root = fileURLToPath(new URL("..", import.meta.url));
const types = { ".js": "text/javascript", ".html": "text/html", ".wasm": "application/wasm" };
const server = createServer((req, res) => {
  const path = decodeURIComponent(new URL(req.url, "http://x").pathname);
  const file = path === "/speech.wav" ? wav : path.startsWith("/weights/") ? join(weights, path.slice(9)) : join(root, path);
  if (path.includes("..") || !existsSync(file)) return res.writeHead(404).end();
  res.writeHead(200, { "content-type": types[extname(file)] ?? "application/octet-stream" }).end(readFileSync(resolve(file)));
}).listen(0, "127.0.0.1");
await new Promise((ok) => server.once("listening", ok));
const url = `http://127.0.0.1:${server.address().port}`;

let bad = 0;
for (const browserName of names.length ? names : ["chromium"]) {
  const browser = await pw[browserName].launch();
  const page = await browser.newPage();
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto(url + "/web/index.html");
  for (const [name, m] of Object.entries(MODELS)) {
    if (!existsSync(join(weights, name))) continue;
    const files = Object.fromEntries(Object.keys(m.files).map((f) => [f, `${url}/weights/${name}/${f}`]));
    const r = await page.evaluate(async ({ name, kind, files, text }) => {
      const { Speech, decode16k } = await import("./speech.js");
      const s = new Speech(), t0 = performance.now(), took = (t) => Math.round(performance.now() - t);
      try {
        const info = await s.load(name, null, { files });
        const out = { load_ms: took(t0) };
        if (kind === "asr") {
          const pcm = await decode16k(await (await fetch("/speech.wav")).arrayBuffer());
          let t = performance.now();
          out.text = await s.call("transcribe", { pcm });
          out.first_ms = took(t);
          t = performance.now();
          await s.call("transcribe", { pcm });
          out.again_ms = took(t);
          const push = [];
          for (let i = 0; i < pcm.length; i += 1280) {
            t = performance.now();
            await s.call("push", { pcm: pcm.slice(i, i + 1280) });
            push.push(took(t));
          }
          out.streamed = await s.call("finish");
          push.sort((a, b) => a - b);
          out.push_ms = { median: push[push.length >> 1], max: push.at(-1) };
          out.audio_ms = Math.round(pcm.length / 16);
          out.ok = out.text.length > 0 && out.streamed.length > 0;
        } else {
          for (const k of ["first", "again"]) {
            const t = performance.now();
            let n = 0, peak = 0;
            await s.call("speak", { text }, ({ pcm }) => {
              if (!n) out[k + "_sound_ms"] = took(t);
              n += pcm.length;
              for (const v of pcm) peak = Math.max(peak, Math.abs(v));
            });
            out[k + "_ms"] = took(t);
            out.audio_ms = Math.round((n / info.sampleRate) * 1000);
            out.ok = out.audio_ms > 1000 && peak > 0.05 && peak < 4;
          }
        }
        return out;
      } catch (e) {
        return { ok: false, error: e.message };
      } finally {
        s.close();
      }
    }, { name, kind: m.kind, files, text: m.text ?? "The quick brown fox jumps over the lazy dog." });
    if (!r.ok) bad++;
    console.log(JSON.stringify({ browser: browserName, model: name, ...r }));
  }
  if (errors.length) {
    bad++;
    console.log(JSON.stringify({ browser: browserName, ok: false, errors }));
  }
  await browser.close();
}
server.close();
process.exit(bad ? 1 : 0);
