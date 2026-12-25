// Download a model's files, as a page would, into a folder: for selftest.mjs, for the
// command lines and for phone apps.
//   node fetch.mjs <model> <dir>     (no arguments: list the models)
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { MODELS } from "./models.js";

const [name, dir] = process.argv.slice(2);
if (!MODELS[name] || !dir) {
  for (const [k, m] of Object.entries(MODELS)) console.log(`${k}\t${m.kind}\t${m.mb} MB\t${m.languages}`);
  process.exit(name ? 1 : 0);
}
let total = 0;
for (const [file, url] of Object.entries(MODELS[name].files)) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  const bytes = new Uint8Array(await res.arrayBuffer());
  const path = join(dir, file);
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, bytes);
  total += bytes.length;
}
console.log(`${dir}: ${(total / 1e6).toFixed(1)} MB`);
