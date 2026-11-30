// The networks the page offers, where their files are, and what to dream with
// each. Every Hub file here is served with CORS headers; "server" paths are
// what `just fetch-deepdream-models` writes under weights/vision/.

const hub = (repo, file) => `https://huggingface.co/${repo}/resolve/main/${file}`;

export const MODELS = {
  googlenet: {
    label: "GoogLeNet (Inception v1)",
    size: "52 MB",
    about: 'torchvision\'s weights as safetensors, from <a href="https://huggingface.co/lucid-dl/googlenet" target="_blank">lucid-dl/googlenet</a>. The original DeepDream network.',
    hub: { weights: hub("lucid-dl/googlenet", "IMAGENET1K_V1/model.safetensors") },
    server: { weights: "/weights/vision/googlenet-hf/model.safetensors" },
    presets: [
      ["Strokes", "conv3"],
      ["Swirls & eyes", "inception3b"],
      ["Patterns", "inception4c"],
      ["Creatures", "inception4d:97"],
      ["Animal parts", "inception4e"],
      ["Scenes", "inception5a"],
    ],
    selftest: "inception4c,inception3b:12*0.5",
  },
  "dinov2-small": {
    label: "DINOv2 ViT-S/14",
    size: "84 MB",
    about: 'Meta\'s self-supervised ViT, <a href="https://huggingface.co/facebook/dinov2-small" target="_blank">facebook/dinov2-small</a>.',
    repo: "facebook/dinov2-small",
    dir: "dinov2-small",
    selftest: "block6,block3:12*0.5",
  },
  "dinov2-reg-small": {
    label: "DINOv2 ViT-S/14 + registers",
    size: "84 MB",
    about: 'DINOv2 with register tokens (cleaner feature maps), <a href="https://huggingface.co/facebook/dinov2-with-registers-small" target="_blank">facebook/dinov2-with-registers-small</a>.',
    repo: "facebook/dinov2-with-registers-small",
    dir: "dinov2-reg-small",
    selftest: "block6,block3:12*0.5",
  },
  "dinov3-vits16": {
    label: "DINOv3 ViT-S/16",
    size: "82 MB",
    about: 'DINOv3 (RoPE, any resolution) from <a href="https://huggingface.co/Tooony133/dinov3-vits16-pretrain-lvd1689m" target="_blank">an ungated mirror</a> of the gated facebook/dinov3-vits16-pretrain-lvd1689m (DINOv3 license).',
    repo: "Tooony133/dinov3-vits16-pretrain-lvd1689m",
    dir: "dinov3-vits16",
    selftest: "block6,block3:12*0.5",
  },
  "siglip2-base": {
    label: "SigLIP 2 B/16",
    size: "327 MB",
    about: 'Google\'s image–text model, <a href="https://huggingface.co/google/siglip2-base-patch16-224" target="_blank">google/siglip2-base-patch16-224</a>: only the image tower is downloaded (327 MB of the 1.4 GB file, by HTTP ranges). It dreams in text and circuitry.',
    repo: "google/siglip2-base-patch16-224",
    dir: "siglip2-base-patch16-224",
    visionOnly: true,
    selftest: "block6,block3:12*0.5",
  },
};

/** URLs of a model's files for `source` = "hub" | "server". */
export function files(id, source) {
  const m = MODELS[id];
  if (m.hub) return { ...(source === "server" ? m.server : m.hub) };
  if (source === "server") {
    const d = `/weights/vision/${m.dir}`;
    return {
      weights: `${d}/model.safetensors`,
      config: `${d}/config.json`,
      preprocessor: `${d}/preprocessor_config.json`,
    };
  }
  return {
    weights: hub(m.repo, "model.safetensors"),
    config: hub(m.repo, "config.json"),
    preprocessor: hub(m.repo, "preprocessor_config.json"),
    visionOnly: !!m.visionOnly,
  };
}

/** Presets for a loaded model: the catalog's, or five ViT blocks by depth. */
export function presets(id, describe) {
  if (MODELS[id]?.presets) return MODELS[id].presets;
  const n = describe.layers.length;
  const b = (i) => describe.layers[Math.min(n - 1, Math.max(0, i))].name;
  return [
    ["Textures", b(Math.round(n / 4))],
    ["Parts", b(Math.round(n / 2))],
    ["Surfaces", b(Math.round((2 * n) / 3))],
    ["Objects", b(Math.round((5 * n) / 6))],
    ["One channel", `${b(n - 1)}:42`],
  ];
}
