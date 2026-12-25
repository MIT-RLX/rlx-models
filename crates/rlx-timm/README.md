# rlx-timm

Image classifiers on RLX: ViT, ResNet and EfficientNetV2, read from Hugging Face or
timm checkpoint folders (`config.json` + `model.safetensors`). Each checkpoint's own
evaluation transform, labels and head come from its config.

| family | Hugging Face layout | timm layout |
|---|---|---|
| ViT | `ViTForImageClassification`, `ViTModel` | `vit_{tiny,small,base,large}_patch<P>_<size>` |
| ResNet, basic and bottleneck | `ResNetForImageClassification` | `resnet{18,26,34,50,101,152}` |
| EfficientNetV2 | - | `[tf_]efficientnetv2_{s,m,l,xl}`, `efficientnetv2_rw_s` |

Any other architecture, activation, pooling or `model_args` is an error, and so is a
missing, misshapen or unknown tensor. Two kinds of tensor are skipped on purpose:
`num_batches_tracked` (a training counter) and, in a classifier, the ViT pooler and
mask token (the classifier does not use them).

## Use

```bash
hf download google/vit-base-patch16-224 config.json preprocessor_config.json model.safetensors \
  --local-dir weights/vit
cargo run -p rlx-timm --release -- --model-dir weights/vit --image a.jpg --image b.png --top-k 5
# penultimate features, e.g. of google/vit-base-patch16-224-in21k
cargo run -p rlx-timm --release -- --model-dir weights/in21k --image a.jpg --features out.safetensors
```

```rust
use rlx_timm::ImageClassifier;

let mut m = ImageClassifier::builder().model_dir("weights/vit").batch(2).build()?;
let images = [rlx_timm::image::open("a.jpg")?, rlx_timm::image::open("b.png")?];
for p in &m.classify(&images, 5)?[0] {
    println!("{:.4} {}", p.score, p.label);
}
let features = m.features(&images)?;   // before the classifier, one vector per image
let y = m.run(&images)?;               // features, logits and pooler_output together
```

- `--batch` is the compiled batch size; a short last batch is padded and the padding
  dropped. Results agree across batch sizes to float rounding.
- `--test-size` uses the larger test resolution of a timm config (not for ViT, whose
  position table is fixed).
- `--resize` picks whose resize arithmetic to reproduce. `pillow` (default) is Pillow
  13, which resizes some tall images vertically first; `pillow12` is the older order;
  `torchvision` is what transformers uses when torchvision is installed.
- timm's ImageNet configs carry no label names, so those print `class 287`.

## Parity

Against transformers 5 and timm 1.0.32 in float32 on CPU, with two photos and an
odd-sized crop of each. Errors are the largest difference over the largest reference
value. "torch" is how far PyTorch's own logits move with oneDNN off. Pixels are within
2e-7 for every checkpoint.

| checkpoint | features | logits | torch | ms per image, median (best) |
|---|--:|--:|--:|--:|
| `google/vit-base-patch16-224` | 1.1e-6 | 1.2e-6 | 9.9e-7 | 369 (281) |
| `google/vit-base-patch16-224-in21k` | 2.8e-6 | pooler 3.1e-6 | 2.4e-6 | 264 (203) |
| `Falconsai/nsfw_image_detection` | 2.1e-6 | 6.3e-7 | 4.2e-7 | 437 (234) |
| `timm/vit_tiny_patch16_224.augreg_in21k_ft_in1k` | 1.9e-6 | 1.3e-6 | 1.2e-6 | 73 (55) |
| `timm/resnet18.a1_in1k` | 8.5e-7 | 1.1e-6 | 5.4e-7 | 99 (76) |
| `timm/resnet50.a1_in1k` | 3.8e-6 | 2.3e-6 | 9.6e-7 | 568 (367) |
| `microsoft/resnet-50` | 3.8e-6 | 2.4e-6 | 1.4e-6 | 412 (348) |
| `timm/tf_efficientnetv2_s.in21k_ft_in1k` | 6.5e-7 | 6.3e-7 | 5.3e-7 | 692 (627) |
| `timm/efficientnetv2_rw_s.ra2_in1k` | 1.3e-6 | 1.0e-6 | 8.8e-7 | 1704 (801) |

Times are the network alone, batch 1, over 9 runs on a 16-vCPU machine that other jobs
kept busy, and without OpenBLAS (rlx-cpu's pure-Rust fallback). Read them as rough
upper bounds. There is no fair PyTorch time to compare with from that machine.

```bash
cargo test --release -p rlx-timm      # tiny random models, no network
python3 scripts/timm_dump_reference.py real models/resnet18 --images a.jpg b.png
RLX_TIMM_MODELS=$PWD/models cargo test --release -p rlx-timm --test parity -- --nocapture
```

The parity test prints SKIP and passes when `RLX_TIMM_MODELS` is unset. rlx prints a
note that it does not know the variable; that is harmless.

## Status

- Run on CPU only. The other backends have feature flags and have not been tried.
- Run with real weights: the nine checkpoints above. For the other timm sizes only
  the tensor names and shapes are checked against timm.
- The torchvision resize is checked on small synthetic images only.
- Parity starts from decoded pixels. The JPEG decoder here is not Pillow's, so a JPEG
  file can differ slightly before the resize.

Not done:

- `pytorch_model.bin` weights: safetensors only
- patch tokens (`last_hidden_state`), and ViT at another resolution than its own
- ResNet-D/T, ResNeXt, SE-ResNet, EfficientNet v1, `efficientnetv2_b0`-`b3`, `rw_t`, `rw_m`
- timm's `border` crop mode, and `center` crops to a non-square input
- training
