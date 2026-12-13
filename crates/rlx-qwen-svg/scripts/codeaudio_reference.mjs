// Run Qwen-SVG's own CodeAudio decoder on a document, outside a browser.
//
//   node codeaudio_reference.mjs REFERENCE.svg DOC.svg OUT.f32
//
// REFERENCE.svg is any published Qwen-SVG document with an audio track: the
// decoder is the <script> it carries, taken from it at run time (nothing of it
// is copied into this repository). Its `synthesizeAudio` runs on DOC.svg
// (which may be REFERENCE.svg itself, or a document rlx-qwen-svg wrote; a
// scene's embedded track is unwrapped first, as its player does) and
// the samples go to OUT.f32 as little-endian f32. Errors the decoder throws
// are printed as `rejected: …` with exit status 3.
//
// The decoder wants a DOM. Below is a small, separate XML reader standing in
// for DOMParser, so the parity covers parsing as well as synthesis.

import { readFileSync, writeFileSync } from "node:fs";
import vm from "node:vm";

const [reference, docPath, outPath] = process.argv.slice(2);
if (!outPath) {
  console.error("usage: node codeaudio_reference.mjs REFERENCE.svg DOC.svg OUT.f32");
  process.exit(2);
}

function decode(value) {
  return value.replace(/&(#x[0-9a-fA-F]+|#\d+|lt|gt|amp|quot|apos);/g, (_, e) => {
    if (e[0] === "#") return String.fromCodePoint(e[1] === "x" ? parseInt(e.slice(2), 16) : parseInt(e.slice(1), 10));
    return { lt: "<", gt: ">", amp: "&", quot: '"', apos: "'" }[e];
  });
}

class Node {
  constructor(qname, attrs, scope, parent) {
    this.attrs = attrs;
    this.parent = parent;
    this.children = [];
    const ns = { ...scope };
    for (const [k, v] of attrs) {
      if (k === "xmlns") ns[""] = v;
      else if (k.startsWith("xmlns:")) ns[k.slice(6)] = v;
    }
    this.scope = ns;
    const colon = qname.indexOf(":");
    const prefix = colon < 0 ? "" : qname.slice(0, colon);
    this.localName = colon < 0 ? qname : qname.slice(colon + 1);
    this.namespaceURI = ns[prefix] ?? null;
    this.qname = qname;
  }
  getAttribute(name) {
    const hit = this.attrs.find(([k]) => k === name);
    return hit ? hit[1] : null;
  }
  hasAttribute(name) {
    return this.attrs.some(([k]) => k === name);
  }
  get id() {
    return this.getAttribute("id") ?? "";
  }
  getElementsByTagNameNS(ns, local) {
    const out = [];
    const walk = (n) => n.children.forEach((c) => {
      if (c.namespaceURI === ns && c.localName === local) out.push(c);
      walk(c);
    });
    walk(this);
    return out;
  }
}

function parseXml(src) {
  const s = src.replace(/<!\[CDATA\[[\s\S]*?\]\]>|<!--[\s\S]*?-->|<\?[\s\S]*?\?>/g, "");
  const tag = /<(\/?)([^\s/>]+)((?:\s+[^\s=]+\s*=\s*(?:"[^"]*"|'[^']*'))*)\s*(\/?)>/g;
  const attr = /([^\s=]+)\s*=\s*(?:"([^"]*)"|'([^']*)')/g;
  const top = { children: [], scope: {} };
  let cur = top;
  let m;
  while ((m = tag.exec(s))) {
    const [, close, qname, attrText, selfClose] = m;
    if (close) {
      if (cur === top || cur.qname !== qname) throw new Error("mismatched tag");
      cur = cur.parent;
      continue;
    }
    const attrs = [...attrText.matchAll(attr)].map((a) => [a[1], decode(a[2] ?? a[3])]);
    const node = new Node(qname, attrs, cur.scope, cur);
    cur.children.push(node);
    if (!selfClose) cur = node;
  }
  if (cur !== top || top.children.length !== 1) throw new Error("malformed document");
  return top.children[0];
}

class DOMParser {
  parseFromString(source) {
    const documentElement = parseXml(source);
    return { documentElement, querySelector: () => null };
  }
}

const page = readFileSync(reference, "utf8");
const script = /<script[^>]*>\s*(?:<!\[CDATA\[)?([\s\S]*?)(?:\]\]>)?\s*<\/script>/.exec(page)?.[1];
const body = script?.split('window.addEventListener("load"')[0];
if (!body || !body.includes("function synthesizeAudio")) {
  console.error(`${reference}: no CodeAudio decoder script found`);
  process.exit(2);
}
// The script is `(()=>{"use strict"; …functions…; window.addEventListener(…)})();`
// — keep the functions, hand back the entry point.
const start = body.indexOf('"use strict";');
// It runs in a fresh context that sees only DOMParser: no require, process
// or file system, whatever the document carries.
const sandbox = vm.createContext({ DOMParser });
const synthesizeAudio = vm.runInContext(
  `(() => {"use strict";${body.slice(start + 13)}\nreturn synthesizeAudio;})()`,
  sandbox,
  { timeout: 60_000 },
);

// A scene carries its track as a separate document, the CDATA of
// #av-export-audio; the scene player decodes that text, so do the same.
const doc = readFileSync(docPath, "utf8");
const scene = /<metadata\b[^>]*\bid="av-export-audio"[^>]*>\s*<!\[CDATA\[([\s\S]*?)\]\]>/.exec(doc);
let audio;
try {
  audio = synthesizeAudio(scene ? scene[1] : doc);
} catch (e) {
  console.log(`rejected: ${e.message}`);
  process.exit(3);
}
writeFileSync(outPath, Buffer.from(audio.samples.buffer, audio.samples.byteOffset, audio.samples.byteLength));
console.log(`${audio.samples.length} samples at ${audio.rate} Hz`);
