# rlx-nmfp

NMFP — *Enhancing Neural Audio Fingerprint Robustness to Audio Degradation
for Music Identification* (R. O. Araz, G. Cortès-Sebastià, E. Molina,
J. Serrà, X. Serra, Y. Mitsufuji, D. Bogdanov; ISMIR 2025,
[arXiv:2506.22661](https://arxiv.org/abs/2506.22661),
[code](https://github.com/raraz15/neural-music-fp)) — on RLX.

One 128-d unit vector per second of 8 kHz audio, every 0.5 s, trained to
survive background noise, room and microphone responses. A recording is
identified by finding the database run its fingerprints line up with.

- **One graph from samples to fingerprints.** The essentia mel-spectrogram the
  model was trained on (framing, Hann, DFT, mel bands, dB scaling) and the
  network (Chang et al.'s NAFP: eight separable conv blocks, divide-and-encode
  head, L2 norm) compile together and run on any RLX device.
- **Reads the released TensorFlow checkpoints directly** — no TensorFlow, no
  conversion step: `tf_bundle` parses the `.index` table and checks every
  tensor's crc32c.
- **Architecture read off the checkpoint**: block count, widths and every
  conv stride come from tensor shapes; nothing restates the reference's table.
- **Sequence search** as in the reference's `retrieval.py`: exact, or through
  an IVF-PQ index with the reference's FAISS settings (`index`), saved with
  the fingerprints in one file.

## Quick start

```bash
just fetch-nmfp                 # weights/audio/nmfp-triplet (Zenodo, GPL-3.0, ~200 MB)
just nmfp extract --weights weights/audio/nmfp-triplet song.wav -o fps/
just nmfp identify --weights weights/audio/nmfp-triplet --db songs/ --query clip.wav
just features=metal nmfp identify --weights weights/audio/nmfp-triplet --device metal --db songs/ --query clip.wav
```

`extract` writes `rows × 128` f32 `.npy` files, the reference's own format;
`identify` takes audio or those `.npy` files (directories expand to both) and
prints the best aligned tracks with their offsets. Audio is WAV, plus mp3,
AAC / m4a, FLAC and Ogg Vorbis with the default `decode` feature (symphonia);
channels are averaged and other rates resampled (windowed sinc) to 8 kHz.

```rust
use rlx_nmfp::{Database, Device, Nmfp};

let mut nmfp = Nmfp::load("weights/audio/nmfp-triplet".as_ref(), Device::Cpu)?;
let hop = nmfp.config.sample_rate / 2;
let mut db = Database::new(nmfp.arch().emb_dim());
db.add_track("song", &nmfp.fingerprint(&song_8k, hop)?.data)?;
let best = &db.search(&nmfp.fingerprint(&clip_8k, hop)?.data, 10)?[0];
```

`just fetch-nmfp multiposcon` gets the paper's other released model; both
load with the same code.

## Parity

Against the authors' TensorFlow model and essentia frontend
(`scripts/nmfp_reference.py`, float32), five 1 s segments:

| | triplet | multiposcon |
|---|---|---|
| log-mel, max \|diff\| (range [−1, 1]) | 2.2e-5 | 2.2e-5 |
| conv blocks, max \|diff\| / max \|ref\| | ≤ 5e-5 | ≤ 1e-4 |
| fingerprints from audio, max \|diff\| | 6.9e-6 | 2.9e-5 |
| fingerprints from audio, min cosine | 0.99999988 | 0.99999958 |
| TF `mixed_float16` (the released extraction setting) vs TF float32, min cosine | 0.9999977 | 0.9999986 |

Both models hold this on every backend run: CPU (Apple silicon, x86), Metal,
MLX, CUDA (an NVIDIA GPU), ROCm (an AMD integrated GPU), and wgpu and Vulkan
on all three GPU vendors. Every backend is closer to TF float32 than TF's own
mixed-precision extraction is; the worst end-to-end cosine on any of them is
0.9999996.

The graphs compile with strict f32 matmuls (`rlx_nmfp::compile`): the
frontend's DFT is a matmul, and CUDA's default TF32 puts 4.7e-3 into the
log-mel of quiet bands. The conv tower is at parity under TF32 too.

Speed, 5 min of audio (599 fingerprints, graph compile included, M4 Pro):
CPU 1.7 s, Metal 1.3 s, MLX 0.48 s warm (4.6 s on the first run, building its
kernel cache).

## Large databases: the index

```bash
just nmfp index --weights weights/audio/nmfp-triplet --db songs/ -o songs.nmfpdb
just nmfp identify --weights weights/audio/nmfp-triplet --index songs.nmfpdb --query clip.mp3 [--nprobe 40]
```

`index` fingerprints every track under `--db`, trains an IVF-PQ index on
them — FAISS `IndexIVFPQ` as the reference builds it: k-means into 256 lists,
residuals product-quantized to 64 one-byte codes (64 B per fingerprint against
512 B raw), 40 lists probed per query fingerprint — and saves fingerprints,
hop and index to one file. The index only proposes rows; candidate alignments
are scored with the exact fingerprints, as in `retrieval.py`. Training's
nearest-centroid assignment is an RLX graph on `--device`.

On the authors' music and degradations — 600 full FMA tracks from their test
database (45 h, 348,818 fingerprints) and one 30 s query per track made with
their `DegradationLoader` (background noise 0–10 dB SNR, room and microphone
impulse responses, ±0.25 s shift), cut into non-overlapping windows:

| query | windows | exact: track / segment hit | IVF-PQ: track / segment hit | ms/search exact / IVF-PQ |
|---|---|---|---|---|
| 1 s | 35400 | 95.1% / 85.7% | 94.9% / 85.3% | 2.65 / 2.78 |
| 2 s | 11400 | 97.0% / 91.5% | 97.0% / 91.5% | 5.87 / 3.34 |
| 3 s | 6600 | 97.9% / 93.5% | 97.9% / 93.5% | 8.86 / 3.84 |
| 5 s | 3600 | 98.5% / 95.4% | 98.5% / 95.4% | 14.2 / 5.3 |
| 10 s | 1800 | 98.9% / 96.6% | 98.9% / 96.6% | 26.9 / 9.6 |

A *track hit* is the right track at rank 1, a *segment hit* also within one
0.5 s hop of the true position. M4 Pro, fingerprints on Metal, search on the
CPU. Reproduce with `just eval-nmfp REPO DIR [N] [DEVICE]`: it streams only
the degradations and the first N database tracks (~2.8 GB for 600) of the 49 GB
archive, then runs `scripts/nmfp_make_queries.py`, `index` and
`--example eval_retrieval`.

These are not the paper's numbers: 600 tracks are 0.6% of its 100k-track
database (fewer distractors, so higher hit rates), and the queries are made
with the authors' recipe but are not their shipped query set, which sits after
the database in the archive. The recipe's loader passes a list where its own
convolution needs an array (repo HEAD, 2026-10); the script adapts the call.

At 1.2 M random fingerprints (`--example search_bench -- 2000 600 10 ivf`) a
5 s query takes 78 ms exact and 32 ms indexed; training + filling the index
takes 16 s. Probing 40 of 256 lists still scans ~16% of the codes; more lists
(`--nlist`) are the setting for bigger databases (recall at other settings is
not measured here).

### Exact scan on a GPU

`identify --device-scan` (library: `DeviceScan::new` + `Database::search_on`)
keeps the exact scan but runs it on `--device`: the fingerprints are uploaded
once as graph params, each query is a matmul and a grouped `TopK`, and only
the candidates come back to the host, which rescores them. Same results as
the host scan (tested on every backend); whether it is faster depends on the
backend (`--example search_bench -- 2000 600 10 DEVICE`, 1.2 M fingerprints,
5 s query):

| device | host scan | device scan |
|---|---|---|
| CUDA, NVIDIA laptop GPU | 58 ms | 8.5 ms |
| wgpu, NVIDIA laptop GPU | 56 ms | 10.6 ms |
| Vulkan, NVIDIA laptop GPU | 59 ms | 10.5 ms |
| Metal, M4 Pro | 65 ms | 20 ms |
| wgpu, AMD integrated GPU | 73 ms | 40 ms |
| Vulkan, AMD integrated GPU | 75 ms | 46 ms |
| ROCm, AMD integrated GPU | 75 ms | 47 ms |

On the 600-track evaluation above (Metal), `--example eval_retrieval
--device-scan` gives the exact column's hit rates digit for digit. There it
costs ~7.6 ms per search whatever the query length — every run processes a
16-row query block — so it beats the host scan from 5 s queries up (7.9 vs
14.2 ms) and loses on 1 s ones (7.6 vs 2.7 ms).

`TopK` runs over groups of 4096 rows, which gives the backends thousands of
TopK rows to spread over the GPU instead of a query's few; on the NVIDIA GPU
that halves the time against one TopK over all 1.2 M scores (CUDA 19.5 ms,
Vulkan 23 ms). Before rlx's CUDA/ROCm and Vulkan TopK kernels became one
workgroup per row, the ungrouped scan took 4.5 s (CUDA) and 1.6 s (Vulkan).

## Tests

```bash
just test-nmfp                                   # no download
just test-nmfp-parity /path/to/neural-music-fp   # [MODEL] [DEVICE]; fetches weights
NMFP_DEVICE=metal just features=metal test-nmfp
```

- `tests/tiny.rs` — a small NMFP saved by TensorFlow itself with one Adam step
  (`scripts/nmfp_tiny_fixture.py`, 16 mel bands, widths 4–16), compared per
  layer with the authors' TF forward and essentia mel; the released model's
  `.index` (metadata only) as the tensor contract in both directions; batch
  size invariance; a flipped data byte rejected by the checksum.
- `tests/parity.rs` — the real checkpoint, stage by stage, each stage fed the
  reference's input so a mismatch is located, not compounded.

Four planted defects each fail both suites: Keras' LayerNorm epsilon swapped
for PyTorch's, TF `SAME` padding with the odd pixel before, the LayerNorm
affine left in TF's `[F, T, C]` order, and uncentred STFT frames.

The parity reference needs Python 3.11 with TensorFlow, tf-keras and essentia:

```bash
uv venv -p 3.11 .venv-nmfp
uv pip install -p .venv-nmfp/bin/python tensorflow==2.16.2 tf-keras==2.16.0 \
    essentia==2.1b6.dev1110 pyyaml soundfile safetensors
```

## Details that decide parity

- **Essentia builds its mel filterbank in float32**, and the band edges by
  *accumulating* a mel step. The same triangles computed in f64 put 3.3e-4
  into the log-mel, fifteen times everything else; `frontend::mel_filterbank`
  repeats essentia's arithmetic (8e-6 of essentia's matrix).
- **Frames are centred**: essentia's `FrameGenerator(startFromZero=False)`
  starts frame *k* at `k·hop − n_fft/2`, zero-padded, `ceil(len/hop) + 1`
  frames (33 per second). Framing is a pad + reshape + four shifted views.
- **TF `SAME` padding** puts the odd pixel *after*: every stride-2 conv on an
  even size pads `[0, 1]`, so those get an explicit pad.
- **Keras `LayerNormalization(axis=(1,2,3))`** normalizes over all of
  F × T × C and carries a gamma/beta *per element*; its epsilon is 1e-3.
- **One-row inputs.** With few mel bands the frequency axis reaches 1 and a
  3×1 conv sees `[N, C, 1, T]`. rlx-cpu, Metal, MLX, CoreML and wgpu once read
  that shape as a 1-D conv along T (a legacy ONNX-import layout) — max error
  3.1 here; since `rlxmodel` opset 2 it is a plain conv everywhere
  (`rlx_ir::conv_layout`). The released 256-band models never hit this; the
  tiny fixture does.

## Status

- CoreML runs at parity on its CPU + GPU units (the f32 default). Forcing the
  Neural Engine (`RLX_COREML_UNITS=ane`) gives the same numbers, so whether
  any op actually ran there is not verified.
- Not measured: the paper's benchmark itself (100k tracks, 400 GB, and its
  shipped queries). Retrieval was evaluated on a 600-track subset with
  queries made by the authors' degradation code (above).
- The index keeps every fingerprint in RAM for exact scoring (the reference
  memory-maps them from disk), and is not GPU-searched; FAISS's IVF-PQ is
  ported without its GPU kernels, OPQ or re-ranking variants.
- Resampling is windowed sinc, not essentia's libsamplerate, and compressed
  formats decode through symphonia, not FFmpeg; fingerprints of non-8 kHz or
  compressed input are therefore not bit-comparable with the reference's
  extraction (parity is measured on 8 kHz PCM).
- Inference only; `BN: layer_norm1d` / `batch_norm` configs (not used by any
  released model) are rejected.

## License

The NMFP code is GPL-3.0, as is this workspace. The released checkpoints are
GPL-3.0-or-later (Zenodo record 15719945).
