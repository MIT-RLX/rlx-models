import { MODELS } from "./models.js";
import { Player, Speech, decode16k, microphone } from "./speech.js";

const $ = (s, el = document) => el.querySelector(s);
const secs = (ms) => `${(ms / 1000).toFixed(1)} s`;

function fill(select, kind) {
  for (const [name, m] of Object.entries(MODELS))
    if (m.kind === kind) select.add(new Option(`${m.title} (${m.mb} MB, ${m.languages})`, name));
}

/** A worker with the model `select` shows, loaded when first needed. */
function holder(select, status) {
  let speech, name, loading;
  return {
    get() {
      if (name === select.value && loading) return loading;
      speech?.close();
      speech = new Speech();
      name = select.value;
      const { mb } = MODELS[name];
      const current = speech;
      status(`Downloading ${mb} MB`);
      loading = current
        .load(name, (n, done) => status(done ? "Preparing the model" : `Downloading: ${(n / 1e6).toFixed(0)} of ${mb} MB`))
        .then((info) => ({ speech: current, ...info }));
      loading.catch(() => (loading = null));
      return loading;
    },
    drop() {
      speech?.close();
      speech = loading = null;
    },
  };
}

function statusLine(el) {
  return (text, bad = false) => {
    el.textContent = text;
    el.classList.toggle("bad", bad);
  };
}

// Speech to text
{
  const root = $("#asr"), select = $("select", root), out = $(".text", root);
  const mic = $(".mic", root), pick = $(".file", root), input = $("input", root);
  const status = statusLine($(".status", root));
  const model = holder(select, status);
  fill(select, "asr");
  const show = (fixed, tentative = "") => {
    const i = document.createElement("i");
    i.textContent = tentative;
    out.replaceChildren(fixed, i);
  };
  const busy = (on) => (select.disabled = pick.disabled = on);

  let stop = null;
  mic.onclick = async () => {
    if (stop) return stop();
    busy(mic.disabled = true);
    show("");
    try {
      const { speech } = await model.get();
      // While one push runs, what the microphone brings waits and goes in one piece.
      let waiting = [], running = null, failed = null;
      const flush = async () => {
        while (waiting.length && !failed) {
          const pcm = new Float32Array(waiting.reduce((n, b) => n + b.length, 0));
          let at = 0;
          for (const b of waiting) pcm.set(b, at), (at += b.length);
          waiting = [];
          show(...(await speech.call("push", { pcm }, null, [pcm.buffer])));
        }
      };
      const endMic = await microphone((b) => {
        waiting.push(b);
        running ??= flush().catch((e) => {
          failed = e;
          stop?.(); // not returned: it waits for this very promise
        }).finally(() => (running = null));
      });
      stop = async () => {
        stop = null;
        mic.disabled = true;
        try {
          await endMic();
          await running;
          await flush();
          if (failed) throw failed;
          show(await speech.call("finish"));
          status("");
        } catch (e) {
          status(e.message, true);
          model.drop(); // it may be broken, or in the middle of this stream
        }
        mic.textContent = "Start microphone";
        busy(mic.disabled = false);
      };
      mic.textContent = "Stop";
      mic.disabled = false;
      status("Listening");
      if (failed) stop();
    } catch (e) {
      status(e.name === "NotAllowedError" ? "The browser did not allow the microphone." : e.message, true);
      busy(mic.disabled = false);
    }
  };

  pick.onclick = () => input.click();
  input.onchange = async () => {
    const file = input.files[0];
    input.value = "";
    if (!file) return;
    busy(mic.disabled = true);
    show("");
    try {
      const pcm = await decode16k(await file.arrayBuffer()).catch(() => {
        throw new Error(`The browser cannot read ${file.name} as audio.`);
      });
      const { speech } = await model.get();
      status("Transcribing");
      const t = performance.now();
      show(await speech.call("transcribe", { pcm }));
      status(`${secs(pcm.length / 16)} of audio in ${secs(performance.now() - t)}`);
    } catch (e) {
      status(e.message, true);
    }
    busy(mic.disabled = false);
  };
}

// Text to speech
{
  const root = $("#tts"), select = $(".model", root), voice = $(".voice", root), text = $("textarea", root);
  const speak = $(".speak", root), stopBtn = $(".stop", root);
  const status = statusLine($(".status", root));
  const model = holder(select, status);
  fill(select, "tts");
  let player = null, run = 0, making = false;
  const english = text.value;
  let sample = english;
  select.onchange = () => {
    // The example text follows the model's language; the visitor's own text stays.
    const next = MODELS[select.value].text ?? english;
    if (text.value === sample) text.value = next;
    sample = next;
    voice.replaceChildren();
    voice.disabled = true;
  };
  const idle = () => {
    speak.disabled = select.disabled = false;
    stopBtn.disabled = true;
  };
  speak.onclick = async () => {
    if (!text.value.trim()) return status("Enter some text first.", true);
    const mine = ++run;
    speak.disabled = select.disabled = making = true;
    stopBtn.disabled = false;
    player?.close();
    player = null;
    try {
      const { speech, voices, sampleRate } = await model.get();
      if (mine !== run) return;
      if (!voice.options.length) for (const v of voices) voice.add(new Option(v));
      voice.disabled = false;
      player = new Player(sampleRate);
      status("Speaking");
      const t = performance.now();
      let first = 0, n = 0;
      await speech.call("speak", { text: text.value, voice: voice.value || undefined }, ({ pcm }) => {
        if (mine !== run) return;
        first ||= performance.now() - t;
        n += pcm.length;
        player.play(pcm);
      });
      if (mine !== run) return;
      const ms = performance.now() - t;
      status(`First sound after ${secs(first)}; ${secs((n / sampleRate) * 1000)} of audio in ${secs(ms)}`);
    } catch (e) {
      if (mine === run) status(e.message, true);
    }
    if (mine !== run) return;
    making = speak.disabled = select.disabled = false;
    await player?.done(); // Stop still works while the rest plays
    if (mine === run) idle();
  };
  stopBtn.onclick = () => {
    run++;
    player?.close();
    player = null;
    if (making) model.drop(); // the worker is in the middle of a call: only ending it stops that
    making = false;
    status("");
    idle();
  };
}
