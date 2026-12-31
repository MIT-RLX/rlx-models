# rlx-segformer

SegFormer on RLX: semantic segmentation (`SegformerForSemanticSegmentation`) and image
classification (`SegformerForImageClassification`), read from Hugging Face checkpoint
folders. B0 to B5 differ only in the config.

The encoder and the decode head run as one rlx graph; the resize before it and the
resize-and-argmax after it run on the host. The graph is compiled for one input size at
a time and again when the size changes, so any size works, square or not, from 29 pixels a
side with the published configs.

## Use

```bash
hf download nvidia/segformer-b0-finetuned-ade-512-512 \
  config.json preprocessor_config.json model.safetensors --local-dir weights/ade
cargo run -p rlx-segformer --release -- --model-dir weights/ade --image street.jpg --out-dir out
```

```text
street.jpg (612x415)
   35.99%    2  #808000  sky
   33.07%    1  #008000  building
   17.39%    6  #808080  road
    8.05%   20  #804080  car
  ...
  wrote out/street.labels.png and out/street.overlay.png
```

`street.labels.png` holds the class id of every pixel in greyscale (it looks nearly black);
`street.overlay.png` is the photo under the class colours, `--alpha` 0 to 1. An image
classifier such as `nvidia/mit-b0` prints its `--top-k` classes instead.

```rust
use rlx_segformer::{Segformer, open_image};

let mut m = Segformer::builder().model_dir("weights/ade").build()?;
let images = [open_image("street.jpg".as_ref())?];
let map = &m.segment(&images)?[0];          // class ids at the image's own size
for (class, share) in map.shares() {
    println!("{:.1}% {}", share * 100.0, m.config().label(class));
}
map.overlay(&images[0].to_rgb8(), 0.5)?.save("overlay.png")?;
```

`classify` is the classifier's call, and `run_pixels` gives the raw logits of prepared pixels.

- `--size 1024x1024` replaces the preprocessor's size. The published Cityscapes checkpoints
  all say 512 there, including those trained at 1024.
- `--batch` images share a run if they have the same network size; default 1.
- `--resize` picks the resize arithmetic: `torchvision` (default, what transformers 5 runs when
  torchvision is installed) or `pillow` (`SegformerImageProcessorPil`, Pillow 13).

Weights are `model.safetensors` (or its shards) or `pytorch_model.bin`, read without running
pickle code. A missing, misshapen or unknown tensor is an error; the only one not read is
`decode_head.batch_norm.num_batches_tracked`, a training counter. Unsupported config and
preprocessor options are errors too.

## Details that differ from what the files suggest

- `layer_norm_eps` is 1e-6 in the configs, but transformers never reads it: every layer norm
  uses PyTorch's 1e-5, and so does this crate. With 1e-6 the logits are off by 1e-4 to 4e-4.
- `reduce_labels` (old) and `do_reduce_labels` (new) only concern ground-truth maps, where 0
  means "no class": `Preprocess::labels` shifts and resizes such a map. Predicted ids start at
  0 either way, so a predicted ADE20k id is one less than in the dataset's files.
  transformers 5.27 ignores the old name, and so reports `False` for the ADE20k checkpoint
  whose file says `true`; this crate reads both.
- An integer `size` means a square, not the short side.
- The decode head is rewritten before it runs. Its projections, 1x1 fusion and batch norm are
  linear and commute with the upsampling, so they become one matrix per stage applied before it.
  The result is the same to float rounding and the widest convolution leaves the finest grid.

## Parity and speed

Against transformers 5.27 / torch 2.16 on CPU, float32, real weights: two photos and a tall crop of
each at the checkpoint's size, and one photo at other sizes. Pixels are identical in every
case. Logit errors are relative to the largest logit; "torch" is how far PyTorch's own move
with oneDNN off. The last column counts pixels of the final maps that differ.

| checkpoint | input sizes | logits | torch | map pixels |
|---|---|--:|--:|--:|
| `nvidia/segformer-b0-finetuned-ade-512-512` | 512x512, 384x640 | 1.0e-6 | 9.8e-7 | 1 of 1.4 million, in one of five maps |
| `mattmdjaga/segformer_b2_clothes` | 512x512, 384x640 | 8.0e-7 | 7.0e-7 | none |
| `nvidia/segformer-b0-finetuned-cityscapes-1024-1024` | 512x512, 512x1024, 1024x1024 | 1.7e-6 | 1.7e-6 | none |
| `nvidia/mit-b0` | 512x512, 384x640 | 5.0e-7 | 3.9e-7 | - |

Network time for one image, best and median of 5 runs per image over two passes, on a 16-vCPU machine whose load average
was over 40 from other jobs, without OpenBLAS (rlx-cpu's pure-Rust fallback). Rough upper bounds:

| model | input | best | medians |
|---|---|--:|--:|
| B0, segmentation | 512x512 | 0.34 s | 0.46 to 1.6 s |
| B0, segmentation | 1024x1024 | 3.3 s | 6.1 to 6.8 s |
| B2, segmentation | 512x512 | 2.0 s | 2.2 to 5.4 s |
| B0, classification | 512x512 | 0.63 s | 0.79 to 1.0 s |

There is no fair PyTorch time from that machine to compare with. Peak memory of the CLI: 471 MB for
B2 at 512x512, 553 MB for B0 at 1024x1024.

## Tests

```bash
cargo test --release -p rlx-segformer      # tiny random models, no network
python3 scripts/segformer_dump_reference.py real models/ade --images a.jpg b.jpg --sizes 384x640
RLX_SEGFORMER_MODELS=$PWD/models cargo test --release -p rlx-segformer --test parity -- --nocapture
```

`tests/tiny.rs` compares tiny models (four and three stages, odd and non-square inputs, batches),
the processor, label maps and post-processing with transformers' outputs in `tests/fixtures`,
and the tensor list with the headers of six published B0 to B5 checkpoints. `tests/parity.rs` is
the table above; it prints SKIP and passes when `RLX_SEGFORMER_MODELS` is unset. rlx prints a note
that it does not know the variable; that is harmless.

## Status

- Run on CPU only. The other backends have feature flags and have not been tried.
- Run with real weights: the four checkpoints above. For B1, B3, B4 and B5 only the tensor names
  and shapes are checked.
- Parity starts from decoded pixels. The JPEG decoder here is not Pillow's: on one
  970x1455 photo 0.03% of the map's pixels differ from Python's. PNG avoids that.
- A one-class checkpoint gives an all-zero map, as in transformers; threshold the logits of
  `run_pixels` yourself.

Not done:

- sliding-window inference, which the paper uses for Cityscapes
- `SegformerModel` checkpoints without a head, feature maps and attentions as outputs
- activations other than GELU, inputs other than RGB
- nearest and Lanczos `resample`, `do_pad`, `do_center_crop`
- training
