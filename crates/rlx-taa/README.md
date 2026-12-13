# rlx-taa

Learned temporal anti-aliasing: a small U-Net that steers a TAA resolve per
pixel — a 3×3 reconstruction filter for the jittered frame, the history's
clip width, and the blend — trained on-policy on rendered sequences from
threers' `examples/aa_dataset.rs`, and exported as WGSL through `rlx-bake`.

```sh
cargo run --release -p rlx-taa -- train --train train.bin --val val.bin --out runs/taa
cargo run --release -p rlx-taa -- eval --data test.bin --weights runs/taa/best.weights
cargo run --release -p rlx-taa -- export --weights runs/taa/best.weights --size 1920 1080 --out taa
# in ../rlx:
cargo run -p rlx-bake -- taa.graph.json --weights taa.safetensors --opt merge -o taa.rlx
cargo run -p rlx-bake -- shader taa.rlx -o taa
```

`train`'s variants, each measured in threers' anti-aliasing gallery
(`examples/aa_gallery.rs`) before it was kept or dropped:

| Flag | |
|---|---|
| `--lite` | features at half and quarter resolution; within 5% of the full network |
| `--dilate` | the history fetched at the nearest depth of a 3×3, as the renderer does |
| `--full-kernel` | a full-resolution branch for the reconstruction filter; exported as `taa.compose` and run in the renderer's resolve shader, not the network |
| `--flicker W` | the flicker term's weight (default 0.5) |
| `--width A,B` | channel widths (default 16,24; 8,12 lost the thin-wire scenes) |
| `--quarter` | features at quarter resolution (lost on quality) |
| `--no-kernel` | no reconstruction filter (20% worse) |
| `--unroll K` | train through K frames of the network's own history (worse at equal compute) |
| `--lr`, `--steps`, `--batch`, `--crop`, `--every` | optimiser and schedule |

`export` writes `taa.graph.json`, `taa.safetensors` and `taa.compose`;
threers' `scripts/export-learned-taa.sh` runs the whole chain into the
renderer. `compose_full_kernel` is the resolve with the branch, the CPU
reference the renderer's shader transcribes (`tests/compose.rs`).
