// What each model needs: the files a page fetches (name in the checkpoint: URL, pinned
// to a revision), their size and how the page shows it.
const hub = (repo, rev) => `https://huggingface.co/${repo}/resolve/${rev}/`;
const github = (repo, rev) => `https://raw.githubusercontent.com/${repo}/${rev}/`;
const from = (base, names) => Object.fromEntries(names.map((n) => [n.split("/").pop(), base + n]));

const phonon = hub("gradium/phonon-31m-en", "a924866d9e6e2ad91fc3c797d3ef28587f021026");
const voca = hub("n4ze3m/tiny-voca", "5fe06641d0afecb3c04bc9faca2cf64d9b2b1600");
const paradee = hub("sahilmahendrakar/Paradee-8M-v1.3", "b569f5efb789af5ba643a44af348427242ceb784");
const paradeeCode = github("sahilmahendrakar/paradee", "2de547e45da92840a636c499eb0782e988be1e47");
const misaki = github("hexgrad/misaki", "fba1236595f2d2bf21d414ba6e57d25256afada3");
// 3.7.1: the hub has no 3.8.0, which misaki uses. See the README for what differs.
const spacy = hub("spacy/en_core_web_sm", "8fb6f8155286360bf5486fe399e2738d1df7ded2");

const tinyasr = hub("TelegramMessenger/TinyASR", "7a22af6ecb5b28aab96afb92be6b528b079a4d7d");

const earlybird = hub("sahilmahendrakar/Earlybird-29M", "b24d6bd6b92ab2a0ef31e438b775662d495c0860");

const kirinki = hub("FeanorLabs/Kirinki-110M", "1235d822bffaca1bba101d70e9e6ca458c9191cf");
const miskal = hub("freyavoice/miskal-en", "498b3147c4750e775a09d7de59778cbc600a9b82");
const chibiTts = hub("simulacra-inc/chibi-tts", "f1d97065f3bd87586e2af41aef24e9acc8569c95");
const chibiYomi = hub("simulacra-inc/chibi-yomi", "d76d99c3c193db5bdd3086cb1723e80fb70749fd");

export const MODELS = {
  earlybird: {
    kind: "asr",
    title: "Earlybird",
    languages: "English",
    mb: 18,
    files: from(earlybird, ["config.json", "tokenizer.json", "earlybird.safetensors"]),
  },
  // One of 38 packs; the others differ in the file's name, such as models/zh.tzf.gz.
  tinyasr: {
    kind: "asr",
    title: "TinyASR",
    languages: "English, Russian, Ukrainian",
    mb: 35,
    files: from(tinyasr, ["models/en-ru-uk.tzf.gz", "models/silero_vad.onnx.gz"]),
  },
  miskal: {
    kind: "asr",
    title: "miskal",
    languages: "English",
    mb: 8,
    files: from(miskal, ["config.json", "miskal-en.fry", "spm-en-1024-v1.model", "miskal-en-lm.tlm"]),
  },
  // Dictation: leaves out fillers and corrected words, and writes numbers as digits.
  kirinki: {
    kind: "asr",
    title: "Kirinki",
    languages: "English, tidied dictation",
    mb: 84,
    files: Object.fromEntries(
      [
        ...["Preprocessor", "Decoder", "JointDecision", "KirinkiEdit"].flatMap((m) => [
          `coreml/${m}.mlmodelc/model.mil`,
          `coreml/${m}.mlmodelc/weights/weight.bin`,
        ]),
        ...["parakeet_vocab.json", "kirinki_edit_vocab.txt", "kirinki_edit_config.json"].map((n) => "coreml/" + n),
      ].map((n) => [n, kirinki + n]),
    ),
  },
  "tiny-voca": {
    kind: "tts",
    title: "tiny-voca",
    languages: "English",
    mb: 8,
    files: from(voca, ["gguf/tiny-voca-js.gguf"]),
  },
  paradee: {
    kind: "tts",
    title: "Paradee",
    languages: "English, Hindi, French, Spanish",
    mb: 30,
    files: {
      ...from(paradee, ["config.json", "onnx/paradee_int8.onnx"]),
      ...from(paradeeCode + "paradee/data/", ["g2p.json.gz", "g2p.onnx"]),
      ...from(misaki + "misaki/data/", ["us_gold.json", "us_silver.json", "gb_gold.json", "gb_silver.json"]),
      ...Object.fromEntries(
        ["tokenizer", "tok2vec/model", "tagger/model", "tagger/cfg", "vocab/lookups.bin"].map((n) => [
          "en_core_web_sm/" + n,
          spacy + n,
        ]),
      ),
    },
  },
  "chibi-tts": {
    kind: "tts",
    title: "chibi-tts",
    languages: "Japanese",
    mb: 10,
    text: "きょうはいい天気ですね。散歩に行きましょう。",
    files: {
      ...from(chibiTts, ["chibi-runtime/chibi-tts-int4.gguf"]),
      ...from(chibiYomi, ["chibi-runtime/chibi-yomi-int4.gguf", "words.tsv"]),
    },
  },
  phonon: {
    kind: "tts",
    title: "Phonon",
    languages: "English",
    mb: 65,
    files: from(phonon, ["config.json", "tokenizer.model", "model.q8.gguf", "default-voice.safetensors"]),
  },
};
