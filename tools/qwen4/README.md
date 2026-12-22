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
- `--load-mode direct|buffered`: how routed experts are read from the trunk file, at start-up with
  `--ram-experts` and on every miss without it. `direct` (the default) reads unbuffered
  (`FILE_FLAG_NO_BUFFERING` / `O_DIRECT`), so the 20 GB file never passes through the OS file cache;
  `buffered` is the old behaviour.
- `--cpu-experts N` (or `QWEN4_CPU_EXPERTS=N`), with `--ram-experts`: the experts a decode token
  misses in VRAM are computed on N CPU threads from their page-locked host copies (AVX2 or AVX-512
  VNNI dots on Q8_K activations, as llama.cpp's CPU backend does), while the GPU runs the ones it
  holds, instead of being waited for over PCIe. Meanwhile up to 8 of the most used experts still in
  RAM move into VRAM per token, in place of the least used there. The copy engines do that in the
  background and no token waits for it. On an i9-11900KB with 10 threads this is the fastest decode
  here (see the changelog); prefill is unchanged. If the CPU ever fails to answer a layer within
  about a second the GPU stops waiting, the mode turns itself off and misses are copied in again.
  Tuning knobs: `QWEN4_MOVES` (per token, at most 8; 0 = none), `QWEN4_MOVE_MARGIN` (how many more
  uses than its victim a newcomer needs, 1) and `QWEN4_MOVE_FADE` (uses fade by 1/2^n a token, 8).
- `--draft N`, with `--ram-experts` (in `serve`; off by default): n-gram drafting, up to N tokens at a time. When the
  last 8 tokens have been seen before in the context, the tokens that followed them there are guessed to follow
  again, run in one batch, and checked against what the sampler picks after each. It helps where the
  output repeats the context, such as a file being rewritten. See "N-gram drafting" below.

Environment variables that help with debugging:

- `QWEN4_TRACE` prints intermediate tensors the way `llama-eval-callback` does, for a per-tensor diff.
- `QWEN4_DENSE` turns QSA selection off in the CPU reference.
- `QWEN4_NO_SWAP` (measurement only: the output is wrong) keeps the expert cache's bookkeeping but
  copies no expert, which bounds what hiding the miss copies could gain.
- `QWEN4_DUMP_LOGITS=file` saves each CLI decode step's log-probs; `QWEN4_CMP_LOGITS=file` compares
  a run (same `--force` tokens) against them: mean and max KL, top-1 agreement.
- `QWEN4_CPU_EXACT` makes `--cpu-experts` use f32 activations against dequantised rows (slow), and
  `QWEN4_CPU_SIMD=scalar|avx2` keeps it off the faster dots.
- `QWEN4_KERNEL_TIMES` prints each kernel's launches and GPU time per token after a CLI decode (this runs
  without the captured graph and with a time stamp after every kernel, so the total is about twice the real one).
- `QWEN4_CHECK_CACHE`, after a CLI decode, compares every expert in VRAM and RAM with the model file.
- `QWEN4_ROUTES=file` (with `QWEN4_MOVES=0`) records the experts each token uses, to try placement
  rules offline. The CLI also prints how long the CPU worked and how long the GPU waited for it.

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
expert-cache hit rate (llama.cpp's best configuration: 37.3 tok/s).

Decode attention splits each head's cells over 16 blocks and merges them (online softmax), and QSA
selection (score the pooled blocks, pick the top 512 by bisection on the score bits) runs on the device,
so the token stays one CUDA graph at any context. After a 1500-token prompt decode went from 24.5 to
28.7 tok/s. Past 2k cells, decode is dominated by expert-cache misses rather than attention: after a
2048-token prompt, 64 tokens spent 2.2 s of 3.7 s in `expert_swap` (82–86% hits) and 0.09 s in
attention. A prefill reads experts without touching the cache, so at its end the experts the last 4
prompt tokens chose are brought in, as decode would have: after a 1500-token prompt decode goes from
28.7 to 30.7 tok/s (hits 92.5% → 93.8%), at no measurable prefill cost. Warming 16 or 64 tokens raises
decode further (33.4, 36.3 tok/s) but adds 0.4 and 1.7 s to the prefill.

### Batched prefill

Prompts are processed in chunks of 256 tokens (`QWEN4_BATCH`) inside super-chunks of up to 4096
(`QWEN4_SUPER`), layer by layer: each layer runs its attention half for every chunk, then its FFN half.
The matrix products run on the tensor cores (int8 `mma.sync` m8n8k16, sm_75) against the chunk's
activations quantised to int8, for Q8_0 and for the expert formats (Q4_K, Q5_K, IQ4_XS);
`QWEN4_NO_MMA` falls back to dp4a. The GDN, conv and PLE recurrences run sequentially inside one kernel
each, attention uses online softmax with QSA selection on the device, and the routed (token, slot)
pairs are grouped by expert on the device. A layer's routed experts that are not in VRAM are copied by
the copy engine into a staging ring on a side stream: the next layer's experts go into the slots the
current layer leaves free while it runs. The staging ring and the residuals of later chunks live in an
arena that decode uses as ordinary expert-cache slots; before a long prefill the arena's experts are
written back to host memory. `QWEN4_NO_BATCH` turns batching off.

| 2048-token prompt | time | rate |
|---|---|---|
| one token at a time | 68.9 s | 30 tok/s |
| batched, 256-token chunks, dp4a | 21.1 s | 97 tok/s |
| + super-chunks, staging, overlap, arena | 15.0 s | 137 tok/s |
| + tensor cores for Q8_0 | 10.1 s | 203 tok/s |
| + tensor cores for experts | 7.8 s | 263 tok/s |
| + staging ring, grouping on the device | 6.9 s | 297 tok/s |
| + PLE rows by positioned reads | 5.9 s | 347 tok/s |
| llama.cpp (same card) | | 359 tok/s |

Against llama.cpp: mean KL 0.0222 on 5 × 128 (top-1 94.0%), 0.0208 on one 4096-token chunk (PPL 5.2271
against llama.cpp's 5.2295, top-1 93.1%). The 2048-token run is now 4.5 s of kernels (expert products
2.2 s, dense products 0.8 s, attention 0.8 s) and 2.0 s of expert copies over the bus (12.4 GB at
6.1 GB/s), mostly overlapped. The PLE table is read with positioned reads rather than through the
mapping: its rows are scattered over 12.8 GB, and a page fault per row cost about 40 µs.

The arena costs decode about 50 cache slots (91.0% hits against 93.3%). Decode after an 11-token prompt
is 27.4 tok/s, against 30.2 without the arena (both measured with the model on a different disk than
the 35–37 tok/s runs above).

`--decode N --force a,b,c` decodes the given tokens instead of the greedy ones, so runs being compared
do the same work. Rounding-level differences (1e-7) change the KL against llama.cpp by up to ±0.003
through expert routing, so smaller KL differences mean nothing.

`QWEN4_BENCH_T=256 qwen4 --bench-kernels` times the dp4a and tensor-core Q8_0 products against each
other on random weights (about 1.5 against 10 TOPS at 256 tokens).

### Memory: KV quantisation and expert size classes

`--kv q8` stores the KV cache as int8 with an f16 scale per 32 values (`q4`: 4-bit), about half (a
quarter) of f16. At 4k, mean KL against llama.cpp is 0.0210 with q8 against 0.0208 with f16, and 0.0336
with q4. The QSA indexer's raw keys are kept in a ring of 2112 positions rather than one per cell: only
the block being completed reads them.

The expert cache groups layers by the size of their experts (Q5_K, Q4_K or IQ4_XS layers here). Each
class gets VRAM slots and page-locked host spots of its own size, in proportion to its layers, and a miss
evicts the least recently used slot of its own class. Before, every slot and spot had the size of the
largest expert. On the same tokens (`--force`), after a short prompt:

| ctx, KV | slots before | slots after | decode | llama.cpp |
|---|---|---|---|---|
| 32k, f16 | 3239 | 3861 | 32.0 → 34.4 tok/s | |
| 32k, q8 | 3374 | 4022 | 34.8 tok/s | 37.3 |
| 128k, q8 | did not start | 3362 | 32.3 tok/s | 35.6 |
| 256k, q4 | did not start | 3206 | 31.4 tok/s | 34.3 |

128k and 256k used to fail because the experts outside VRAM needed more page-locked memory than Windows
allows (about 15.3 GB here).

The PLE table is read through 16 file handles. Windows serialises the reads of a handle opened for
synchronous I/O, so a single handle made parallel reads sequential: 4096 rows took ~150 ms per chunk,
and now ~20 ms.

Prefill attention runs on the tensor cores (`attn_prefill_tc`, f16 `mma.sync` m16n8k8) when a KV head
serves 8 query heads and hd is 256, as in Qwen4. One block covers a (KV head, token) pair. Each of its
4 warps takes every 4th tile of 16 cells. Scores are computed as S^T = K Q^T, with the cells as rows
and the 8 heads as columns, so no padding is needed. The output is O^T = V^T P^T, transposed with two
warp shuffles (`movmatrix.trans` did this until 2026-12-09; see the known issue below). K and V are
dequantised to f16 in registers for every `--kv` type.
`QWEN4_NO_TC_ATTN` keeps the f32 kernel.

| 4096-token prompt | f32 attention | tensor cores |
|---|---|---|
| prefill | 11.2–11.7 s | 9.1–9.5 s (about 440 tok/s; llama.cpp 359) |
| KL, f16 KV | 0.0208 | 0.0211 |
| KL, q8 KV | 0.0210 | 0.0221 |
| KL, q4 KV | 0.0336 | 0.0349 |

The KL differences are within the noise that expert routing adds (±0.003). They come from rounding P
and V to f16, which llama.cpp's flash attention also does. (The KL figures predate the movmatrix fix
below and have not been re-measured.)

### Known issue: a long prefill is not always repeatable

A prompt longer than one chunk can give slightly different logits from run to run. With the
4095-token test prompt (q8 KV), most runs give a top probability of 0.8561; between 1 run in 10 and
more than half of a set gave something from 0.846 to 0.872 instead. A prompt that fits in one chunk
is repeatable.

There were two causes:

- **Fixed (2026-12-09): `movmatrix.trans` in `attn_prefill_tc`.** On the RTX 2060 (sm_75) its result
  for lanes 12–15 changed from launch to launch with the same input, even with every kernel
  serialised. Each time, one (token, KV head) had a wrong V value in one 16-cell tile, at a dimension
  d ≡ 3 (mod 8), across all 8 of its query heads: 7–50 output values per launch, off by up to about
  2.8× (not rounding noise, but never garbage). Before the fix, every 4k run gave a different result
  (0.848–0.884). The two-shuffle transpose gives the same output on every launch, and the 4k
  prefill takes 9.9 s with either (5 interleaved runs each).
- **Open: host-to-device traffic during compute.** A layer's experts are copied into the staging
  ring while earlier work still runs. Now and then one value goes wrong: the output of an attention,
  GDN or MoE block, or the residual stream right after `hc_post` with all of its inputs unchanged.
  It happens in a different chunk and layer each run. A dummy copy into a buffer nothing reads also
  causes it, and so does copying the experts with a kernel instead of the copy engine, so it is not an
  ordering bug in the staging. A standalone stress test (elementwise kernels plus concurrent copies,
  VRAM nearly full) did not reproduce it. The cause is probably the platform or the driver under load,
  but that is not proven.

`QWEN4_SERIAL_STAGING=1` makes the main stream wait for each layer's staging copies, so nothing is
copied while the layer's kernels run. With that wait, the 4k prompt gave 0.8561 in 10 runs of 10, at
11.2–11.5 s against 9.9 s (about 14% slower), so it is off by default.

## Against llama.cpp

`bench/bench.py` sends llama.cpp's bench workloads: a warm-up, a 128-token count, two 256-token
stories and a ~4.5k-token summary. These are the engine's numbers (server timings, RTX 2060 12 GB) next
to llama.cpp b13024's best configuration for each context:

| Context, KV | Decode, warm | First request | Prefill 4k |
|---|---|---|---|
| 32k, q8 | **38.7** tok/s (llama.cpp 37.3) | **36.1** (33.6) | **362** tok/s (359) |
| 128k, q8 | 35.4 (35.6) | **34.5** (31.5) | **361** (296) |
| 256k, q4 | **36.3** (34.3) | **33.3** (29.3) | **364** (306) |

Each row is the first run on a freshly started server, as llama.cpp's bench does it. Runs vary by about
±1.5 tok/s: four fresh 128k servers gave 35.4, 36.9, 36.5 and 35.7 warm (mean 36.1) and 34.5, 34.0, 35.9
and 33.9 on the first request (mean 34.6). Before the KV cache lent its tail to the expert cache (next
section), warm decode was 34.2 at 128k and 32.3 at 256k.

Tried and dropped: evicting by use count with aging (LFU-DA) instead of least recently used missed
more (19.7 against 16.2 experts per token at 128k), and a smaller VRAM margin for the expert cache
(256 MiB instead of 512) gave 148 more slots but no speedup that stands out from the noise.

### The KV cache lends its tail to the expert cache

Decode speed follows the number of expert slots, because every miss is a copy over the bus. A long
context reserves its whole KV cache up front, but a conversation only reaches the end of it late, if
ever. So the cells past the first 4096 of each attention layer's K and V buffers are carved into
expert slots too: 140 more slots at 32k q8, 620 at 128k q8, 680 at 256k q4. Each lent slot has a spare
page-locked host spot (the arena's slots work the same way).

Before a prefill, a decode step or a slot restore writes a cell, the lent rows that cell reaches are
taken back: their experts go to the spare spots and the slots leave their size class, so a miss
never fills them again. A new conversation lends back the rows that start more than 16384 cells
past what it keeps. The saved prefix's cells are never lent. Greedy output is the same with and
without lending, also across a row that is taken back during decode. `QWEN4_NO_LEND` turns it off. If
the spare spots can't be page-locked, the engine starts without lending.

Forced decode, 256 tokens after a short prompt at 128k q8: 34.9 tok/s without lending, 36.4 with.

### In `kc eval`

With lending and the transpose fix (above), the staged arm of `kc eval` at 128k q8 scored 74/75
(edge cases 72/74, one repeated tool call), against llama-server's 73/75 and 74/75. Before the fix the
same run scored 71/75 and fell into tool-call loops past ~90k tokens (91 repeated calls). A fact
placed at the start of a 79k-token prompt is recalled with lending on, off, and with f32 attention.

## N-gram drafting

`serve --draft 31` keeps an index of the request's tokens (`src/spec.rs`) and drafts from the last place the
current ending was seen. The draft doubles while guesses hold and shrinks when they fail; a guess that is wrong
from the start asks for a longer match next time. Every token is still sampled from the model's own logits,
one draw per token, so drafting changes the speed, not the distribution. As with a prefill, a batch rounds
differently from single steps, so a near-tie can fall the other way.

- **The batch** is a prefill chunk of the picked token and the draft, with the output head on every row.
- **Going back.** KV rows and indexer keys are indexed by position, so a wrong guess's are simply written over. The
  recurrent states (GDN, its conv, the PLE conv: 66 MB) are copied before the batch, and the batch keeps what its
  recurrences read. After a wrong guess the copies are restored and only the recurrences run again, up to the
  last right token; no attention or expert is recomputed.
- **Missing experts.** A batch uses far more distinct experts than a token does (about 1,100 outside VRAM in a
  32-token batch of a file rewrite). With `--cpu-experts` the CPU computes them, reading each from RAM once for all
  the tokens that use it, while the GPU runs the ones it holds. Without `--cpu-experts` up to 64 a layer are
  copied into VRAM for the batch. `QWEN4_DRAFT_FETCH` sets that number, also with `--cpu-experts` (0 there).
- `timings` in a response gains `draft_n` and `draft_n_accepted`, and the server logs the batches and their time.
- `QWEN4_DRAFT_MATCH` sets how many tokens have to match (8).

Speeds (`bench/draft_bench.py`, IQ4_XS, q8 KV, `--cpu-experts 10`) are in the CHANGELOG: a file rewrite goes from
41 to 102 tok/s at 32k with `--draft 31`, and text that repeats nothing keeps its speed. 63 is a little faster on the
rewrite (110) and slower on the rest (42 against 45).

It costs VRAM: 89 of 4,162 expert slots at 32k with 31 tokens. With `--cpu-experts` that alone can change the
wording of a greedy reply, even one where nothing is drafted: other experts run on the CPU, which rounds
differently from the GPU. Without `--cpu-experts` a story that drafted nothing was the same with `--draft 31`
and without.

`--gpu --draft N --tokens a,b,c --force d,e,f --check-draft` runs batches with wrong tokens in them against single
steps, and compares the state after going back with a batch of just the right tokens: the same to the bit when
nothing moves between VRAM and RAM (`QWEN4_MOVES=0 QWEN4_DRAFT_FETCH=0`). `bench/draft_bench.py` times a file
rewrite, fresh code and a story against a running server.

## Profiles and PLE modes

```
qwen4 tune --model trunk.gguf --ple ple.gguf            # writes trunk.profile.json next to the model
qwen4 serve --model trunk.gguf --ple ple.gguf --profile trunk.profile.json [--preset ultra]
```

`tune` measures the machine and writes a run profile with three presets: compact (32k), balanced (128k,
the default) and ultra (256k). Each preset's settings are chosen by building the model with them, not
by formula:

- the KV type: q8, or q4 when q8 does not start;
- whether routed experts are page-locked in RAM: yes when the driver allows it;
- the PLE read mode.

The profile records the machine (VRAM, RAM, PLE table size), each preset's expert slots, prefill and
decode on random tokens, and the reason for each choice. Flags override the profile:
`--ctx`, `--kv`, `--ple-mode`, `--expert-mib`, and `--ram-experts`/`--no-ram-experts`. On this machine
all three presets start with q8 KV (4022, 3361 and 2466 expert slots), in about 2 minutes of tuning.

`--ple-mode` sets how PLE rows are read:

- `read`: positioned reads through 16 handles, from the OS file cache when it has them. The default.
- `direct`: unbuffered sector reads, so no cache and no RAM.
- `mmap`: copies from the mapping.
- `ram`: the whole 11.9 GiB table loaded at start.

`--bench-ple` times each mode on random rows. On the Optane drive, end to end:

| mode | 4096-token prefill | decode (same 255 forced tokens) | 4096 random rows (bench) |
|---|---|---|---|
| read | 9.0–9.3 s | 24.7 tok/s | 18–19 ms |
| mmap | 9.2–9.6 s | 24.2 | 7–8 ms |
| direct | 10.3–10.7 s | 24.4 | 90–95 ms |
| ram | 9.1 s | 23.3 | 0.17 ms (5 s to load) |

The row benchmark ranks mmap ahead of read, but end to end read wins. PLE is a small share of the work
(about 0.1 ms of a 28 ms decode step), and `ram` costs more in memory pressure than it saves. `tune`
times the modes end to end for that reason. It keeps read unless another mode's slower pass beats
read's faster one, because decode varies by several percent between runs.

## Serving

```
qwen4 serve --model trunk.gguf --ple ple.gguf --ram-experts --ctx 32768 --kv q8 --port 8090 --alias qwen4-35b
```

An OpenAI-compatible server in llama-server's dialect: `/health`, `/v1/models` and
`/v1/chat/completions` (streaming or not, tool calls, `reasoning_content`, `usage`, `timings`,
`chat_template_kwargs.enable_thinking`, `reasoning_effort`, `thinking_budget_tokens`, and the usual
sampler fields). One request runs at a time. The model state after each prompt is kept, so a request
whose prompt extends the previous one only processes the new tokens. `--render file.json` prints the
prompt the server would build for a request body.

`stop` (a string or a list) ends the content at the first stop string. The text is held back while it
could be the start of one.

Anthropic's Messages API is served too: `/v1/messages`, streaming or not, and
`/v1/messages/count_tokens`. A request is translated to the chat form above:

- `system` becomes a system message.
- `tool_use` and `tool_result` blocks become tool calls and tool messages.
- `thinking` blocks become `reasoning_content`.
- `thinking: {type: "enabled", budget_tokens}` turns reasoning on with that budget. Thinking is off
  otherwise, as in the Messages API.
- `stop_sequences` become `stop`.

Output comes back as `thinking`, `text` and `tool_use` content blocks. A stream sends Anthropic's
events: `message_start`, `content_block_*`, `message_delta` with `stop_reason` and `message_stop`.
Images are refused. Thinking blocks carry an empty signature.

**JSON output.** `response_format: {"type": "json_schema", "json_schema": {"schema": ...}}`,
`{"type": "json_object"}`, llama-server's `json_schema` and Anthropic's `output_format` all keep the
content to JSON matching the schema. Reasoning stays free; the constraint starts after `</think>`.

- The schema is added to the prompt as a last system message.
- After each sample, a token is kept if the text with it is still a valid prefix of a matching
  document. Otherwise the 4096 likeliest tokens are checked and the pick is made among those
  allowed. That gives the masked distribution, and costs nothing when the model already agrees.
- The end of output is allowed only once the document is complete, and is forced then.
- Whitespace is limited to spaces and one newline with its indentation, so the model cannot pad.
- Strings must be whole UTF-8.

Supported keywords: `type`, `properties`, `required`, `additionalProperties`, `items`, `minItems`,
`maxItems`, `enum`, `const`, `anyOf`/`oneOf`, one-element `allOf` and local `$ref`. An object that
lists properties and says nothing about `additionalProperties` gets no others. Keys may come in any
order. Patterns, lengths and numeric bounds are not enforced.

Decode under a schema ran at 20–33 tok/s, against 28.7 unconstrained on the same prompt.

**Slots.** With `--slot-save-path dir`, `POST /slots/0?action=save` and `action=restore` with a
body of `{"filename": "name.bin"}` save and restore the kept state, as llama-server does. The file
holds the state after the last prompt:

- the tokens;
- the recurrent state and indexer ring (a fixed ~78 MB);
- the KV rows and pooled index keys of those tokens (about 11 KB a token with q8).

A file is only restored into a server with the same model and KV type. `action=erase` forgets the
state. After a restart, restoring a 723-token conversation took 0.12 s; its next turn then ran 5
prompt tokens instead of 728 (0.66 s against 2.8 s).

**Memory limits.** After the weights are loaded, the engine checks that the context fits, together
with a minimal expert cache (one token's experts in every layer). If it does not, it stops before
allocating anything for the context. The error gives what is needed and what is free, the largest
context that fits, and the `--kv` setting that stores the context in less. With 12 GB and f16 KV,
that is about 300k tokens. A context that fits in VRAM can still leave more experts to page-lock in
host RAM than the driver allows; that also stops with an error, not a panic. Allocation failures
under WDDM are reported, not spilled to system memory.
