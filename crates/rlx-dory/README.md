# rlx-dory

NVIDIA Nemotron Labs Dory 2.0 (and 1.0) on RLX: looped language models. In 2.0, fourteen input
layers run once per token, a recurrent block of 24 layers runs one to four times, and fourteen output
layers run once; 1.0 has 16, 40 and 16. More loops cost time, not weights.

- Dory 2.0 mixes gated delta product linear attention (three Householder updates per token), full
  attention and MLPs, and tells every layer after the input block which loop it is in.
- Dory 1.0 is a normalized transformer with full and sliding-window attention.

## Where the architecture is published

Dory 2.0 is not in transformers (5.27.1 has 1.0 only). This crate follows NVIDIA's code in two pull
requests, both open when it was read:

| Part | Source |
| --- | --- |
| Layers, conditioning, seam, KV cache modes | vllm-project/vllm#69214 at `46aa641c` |
| GGUF names and metadata, delta product as single updates | ggml-org/llama.cpp#32766 at `957aeb2e` |
| Dory 1.0 | `modeling_dory.py` of transformers 5.27.1; GGUF names from ggml-org/llama.cpp#30306 |

Self-speculative decoding is described on the model card (draft with one loop, verify with more), but
neither pull request has code for it. The implementation here is this crate's own; its test is that
the text equals plain greedy decoding.

## Checkpoints

| Repository | Revision | Files | Licence |
| --- | --- | --- | --- |
| nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 | `d6a003a0` | safetensors, 8.2 GB | OpenMDW-1.1 |
| nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF | `a08b6fd5` | BF16, 8.2 GB | OpenMDW-1.1 |
| ai-laboratories/Dory2.0-4B-GGUF | `9986f32e` | Q4_K_M 2.7 GB, Q8_0 4.4 GB | OpenMDW-1.1 |
| nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 | `ee517dd3` | safetensors, 8.0 GB | OpenMDW-1.1 |
| nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-GGUF | `df53755c` | Q5_K_M 3.7 GB | OpenMDW-1.1 |

Which of them were run is under Measured. BF16 and GGUF block types stay packed in memory. The
NVFP4 repository and other files with per-tensor quantization in `config.json` are refused with an
error.

## Command line

```sh
cargo run --release -p rlx-dory -- --model Dory2.0-4B-Q4_K_M.gguf \
    --prompt "What is the capital of France?" --no-think --loops 2 --verbose
```

`--model` takes a .gguf file or a directory with `config.json`, the safetensors files and
`tokenizer.json`. The chat template and the tokenizer come from the checkpoint. `--help` lists all
options; the ones particular to this model:

- `--loops N`: passes through the recurrent block, chosen per request.
- `--draft N`: draft up to 7 tokens with one loop and verify them together with all loops. Greedy
  only, and the text is that of plain decoding.
- `--max-tokens N`: the caches start with room for the prompt and at most 512 new tokens and double
  when the text outgrows them, so a high limit costs nothing until it is used. Each doubling compiles
  the graphs again and gives up the old ones.
- `--kv-cache last_loop`: the loops share the attention cache of the last one, which saves memory.
  Tokens of one chunk see each other as the current loop left them and earlier chunks as the last
  loop left them, so the result depends on `--chunk`, and `--draft` is refused.

## Library

```rust,no_run
use rlx_dory::{Dory, Request, Text};
use rlx_runtime::Device;

fn main() -> anyhow::Result<()> {
    let path = std::path::Path::new("Dory2.0-4B-Q4_K_M.gguf");
    let (model, text) = (Dory::open(path, Device::Cpu)?, Text::open(path)?);
    let message = serde_json::json!({"role": "user", "content": "What is the capital of France?"});
    let request = Request {
        prompt: text.encode(&text.chat(&[message], false, &[])?)?,
        loops: Some(2),
        ..Request::default()
    };
    let answer = model.generate(&request, &mut |_| Ok(true))?;
    println!("{}", text.decode(&answer.tokens)?);
    Ok(())
}
```

`Sequence` gives logits token by token or for a whole prompt.

## Tests

`cargo test -p rlx-dory` runs tiny random models against fixtures of the reference code
(`scripts/dory_dump_reference.py tiny`), three of 2.0 with different options and one of 1.0: every loop count, both cache modes, safetensors and GGUF,
cached decoding against recomputation, speculative against plain decoding, and broken input.
`tests/real.rs` compares a published checkpoint and is skipped unless its variables are set:

```sh
python scripts/dory_dump_reference.py text TOKENIZER_DIR text.json
python scripts/dory_dump_reference.py logits CHECKPOINT logits.safetensors --tokens ids.json --loops 1,2,4
RLX_DORY_MODEL=CHECKPOINT RLX_DORY_TEXT=text.json RLX_DORY_LOGITS=logits.safetensors RLX_DORY_DRAFT=1 \
    cargo test --release -p rlx-dory --test real -- --nocapture
```

## Measured

Conditions: rlx CPU backend, 6 threads on a Xeon W-2140B, 23 GB of memory, no GPU,
other work on the machine (load 3 to 15), so times are the better of two runs and still pessimistic.

Logits of every position of a 48-token chat against `scripts/dory_dump_reference.py` in f32
(PyTorch 2.16; the largest difference is divided by the largest logit). The published pull requests
themselves were not run: the script is a transcription of their code.

| Weights | Loops, cache | Largest difference | Same next token |
| --- | --- | --- | --- |
| 2.0 Q4_K_M (ai-laboratories), whole | 1, 2, 4, per_loop | 1.0e-6 | 48 of 48 |
| 2.0 Q4_K_M, whole | 2, last_loop, chunks of 24 | 1.0e-6 | 48 of 48 |
| 2.0 BF16 safetensors, 7 of the 52 layers | 1, 4, per_loop | 2.0e-6 | 48 of 48 |
| 2.0 BF16 safetensors, 7 of the 52 layers | 4, last_loop, chunks of 20 | 1.0e-6 | 48 of 48 |
| 1.0 Q5_K_M (NVIDIA), whole | 1, 2, 4, per_loop | 3.9e-6 | 48 of 48 |
| 1.0 BF16 safetensors, 7 of the 72 layers | 1, 2, 4, per_loop | 2.1e-6 | 48 of 48 |

The tokenizer and chat template of 2.0 (from the GGUF) and of 1.0 match transformers on
the texts and conversations of the `text` command, with tools and with and without reasoning, and
on five more conversations with nested tool definitions, calls and results.

Generation with the 2.0 Q4_K_M file, 27 prompt tokens:

| | 1 loop | 4 loops |
| --- | --- | --- |
| Opening the file and compiling, file in the page cache | 3.2 s | 3.2 s |
| Prompt | 1.23 s | 2.64 s |
| Decoding, tokens per second | 7.7 | 3.35 |
| Caches and states | 33.8 MB | 83.1 MB |
| Peak memory of the process | 5.0 GB | 5.0 GB |

That was with `--max-tokens 48`, caches with room for 256 tokens. With the default of 512 new tokens there is
room for 1024, and the caches take 71.5 and 177.4 MB.

The 1.0 Q5_K_M file, same prompt, under a higher load: opened in 7.8 s, decoded 2.2, 1.8 and 1.2 tokens
per second with 1, 2 and 4 loops, caches of 75.5, 117.4 and 201.3 MB, peak memory 5.8 GB.

A prompt of 778 tokens took 39.8 s with 2.0 and 4 loops. Under heavier load the same machine was three
times slower.

Speculative decoding gave the text of plain decoding on both prompts tried with 2.0 and 1.0, and the
one-loop drafts were nearly always right (between 36 of 40 and all), but it was **not faster** here:
with 2.0, 1.8 to 2.8 tokens per second against 2.8 and 2.9 plain, and with 1.0 0.6 to 0.8 against
0.8 and 0.9, the first use of each draft length including the compilation of its
graphs. On this CPU verifying several tokens together costs nearly as much as one after the other.

## Not run

- Every GPU backend (metal, mlx, cuda, rocm, gpu, vulkan).
- The whole BF16 checkpoints of 2.0, safetensors or GGUF, end to end; only the seven layers above.
- The Q8_0 file of 2.0.
- The whole BF16 checkpoint of 1.0, and `last_loop` with 1.0 weights (tiny models only).
- Prompts over 778 tokens, up to the 262144 the configuration allows.
- NVIDIA's or llama.cpp's own programs, for comparison of speed.
