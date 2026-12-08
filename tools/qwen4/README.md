# qwen4

The Qwen4 forward pass (`qwen4exp` GGUF: Qwen4-35B-A3B and its PLE table) written from scratch in Rust,
in two forms:

- a **CPU reference**: f32 activations, weights dequantised as they are used. It is slow (about 10 s per
  128 tokens), and it is what everything else is checked against.
- a **CUDA decoder** (`--features cuda`): one token at a time. Non-expert weights live in VRAM in their
  GGUF formats. The routed experts are paged into an LRU cache of VRAM slots. Kernels are compiled to PTX
  by `build.rs` and launched through the driver API, so the binary needs only the NVIDIA driver.

Both are checked against llama.cpp b13024 (`src/models/qwen4exp.cpp`), the only other implementation.

## What it covers

- GGUF loading, including the split layout (trunk + separate PLE file), for the tensor types the model
  uses: F32, F16, BF16, Q8_0, Q4_1, Q4_K, Q5_K, IQ4_XS.
- Hyper-connections (4 streams), 30 Gated DeltaNet layers with conv and recurrent state, and 10 gated
  full-attention layers with partial RoPE and QSA sparse selection (indexer, pooled keys, top 2048 cells).
- 256-expert MoE with 8 used plus the gated shared expert, and the n-gram PLE block at layer 1.
- The tokenizer: byte-level BPE with the Qwen3.5 pre-tokenizer and `ignore_merges`, control tokens split
  out first. It matches `llama-tokenize`.
- The MTP block is loaded but not run.

## Checking it against llama.cpp

Save llama.cpp's log-probs on a fixed text, then compare:

```
llama-perplexity -m trunk.gguf --ple ple.gguf -c 128 -b 128 -f bench/e1/text.txt --kl-divergence-base base.bin
qwen4 --model trunk.gguf --ple ple.gguf --kl-base base.bin            # CPU reference
qwen4 --model trunk.gguf --ple ple.gguf --kl-base base.bin --gpu      # CUDA decoder
```

`--kl-base` reports perplexity, mean and max KL against the base, and top-1 agreement, scored the same
way `llama-perplexity --kl-divergence` scores them. Other modes:

- `--tokens 1,2,3` prints the top next tokens. With `--gpu --decode N` it also times N greedy tokens.
- `--tokenize "text"` prints token ids.

GPU options:

- `--ctx N`: KV cells, 8192 by default.
- `--expert-mib N`: VRAM for the expert cache. By default it takes all that is left, less 512 MiB.
- `--ram-experts`: reads every routed expert into RAM at start-up, page-locked where the driver allows.
  A cache miss is then one DMA rather than a read of the model file.

Two environment variables help with debugging:

- `QWEN4_TRACE` prints intermediate tensors the way `llama-eval-callback` does, for a per-tensor diff.
- `QWEN4_DENSE` turns QSA selection off in the CPU reference.

## Results (2026-12-08, RTX 2060 12 GB)

Logits against llama.cpp's CUDA build, on 5 × 128-token chunks of `bench/e1/text.txt`:

| | mean KL | max KL | top-1 | PPL |
|---|---|---|---|---|
| CPU reference | 0.0280 | 0.437 | 90.8% | 4.972 |
| CUDA decoder | 0.0274 | 0.437 | 92.7% | 4.929 |
| llama.cpp CPU build | 0.0255 | 0.507 | 92.4% | 4.863 |
| llama.cpp CUDA build (the base) | | | | 4.746 |

Both implementations here sit at the same distance from llama.cpp's CUDA build as llama.cpp's own CPU
build does. That distance is activation-precision noise, not a structural difference.

At 4k context (one 4096-token chunk), the CPU reference scores PPL 5.210 with QSA selection and 5.206
dense; llama.cpp scores 5.230, and the mean KL is 0.025 either way.

With dp4a Q8_0 matvecs the CUDA decoder's mean KL is 0.0266 on the same chunks, and 0.0203 on one
2048-token chunk at 4k (PPL 5.2264, llama.cpp 5.2295, top-1 93.0%).

Decode on the GPU, after an 11-token prompt, with `--ram-experts`: **35–37 tok/s**, with a 96.5%
expert-cache hit rate (llama.cpp's best configuration: 37.3 tok/s). Prefill still runs one token at a
time, at about 22 tok/s.

## Serving

```
qwen4 serve --model trunk.gguf --ple ple.gguf --ram-experts --ctx 32768 --port 8090 --alias qwen4-35b
```

An OpenAI-compatible server in llama-server's dialect: `/health`, `/v1/models` and
`/v1/chat/completions` (streaming or not, tool calls, `reasoning_content`, `usage`, `timings`,
`chat_template_kwargs.enable_thinking`, `reasoning_effort`, `thinking_budget_tokens`, and the usual
sampler fields). One request runs at a time. The model state after each prompt is kept, so a request
whose prompt extends the previous one only processes the new tokens. `--render file.json` prints the
prompt the server would build for a request body.
