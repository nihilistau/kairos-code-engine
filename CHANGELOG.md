# Changelog — kairos-engine

What changed in the engine, by the day it changed. Numbers are from one card (RTX 2060 12 GB,
Windows/WDDM, a PCIe 3.0 link negotiated at **x8**) on Gemma-4-26B-A4B. Every knob below is
**off by default** in the daemon; the README's knob table says what upstream production arms.
Earlier history (2026-09) is in the README's dated sections and in `STATUS.md`.

## 2026-12-22 — Qwen4: n-gram drafting (`serve --draft N`)

- **`--draft N`** (off by default): tokens that followed the same text earlier in the context are guessed to follow
  again, run in one batch and checked against the sampler. Rewriting `bench/bench.py` with two names changed (1,629
  tokens, greedy, 32k q8, `--cpu-experts 10`) gave the same text with and without it; 86-87% of the guesses held.
- Decode tok/s (`bench/draft_bench.py`, IQ4_XS, `--cpu-experts 10`, server runs from a card under 50 °C):

  | | file rewrite | fresh code | story | runs |
  |---|---|---|---|---|
  | 32k q8, no drafting | 41.1 | 45.3 | 45.3 | 1 |
  | 32k q8, `--draft 15` | 80.9 | 42.8 | 42.6 | 2 |
  | 32k q8, **`--draft 31`** | **102.3** | 45.4 | 45.6 | 2 |
  | 32k q8, `--draft 63` | 110.1 | 42.1 | 42.5 | 2 |
  | 32k q8, llama.cpp b13368 | 36.4 | 35.6 | 39.2 | 1 |
  | 32k q8, llama.cpp, `ngram-mod` | 51.8 | 36.9 | 40.3 | 1 |
  | 128k q8, no drafting | 38.1 | 42.5 | 42.9 | 1 |
  | 128k q8, **`--draft 31`** | **103.7** | 45.2 | 44.4 | 1 |
  | 128k q8, llama.cpp b13368 | 27.7 | 29.1 | 34.8 | 3* |
  | 128k q8, llama.cpp, `ngram-mod` | 40.8 | 29.3 | 34.7 | 1* |

  Only runs with next to no other work on the machine are counted, except those marked *, which had some.
- Copying the 4 most used missing experts per layer into VRAM for each batch was slower (90 on the rewrite), so
  with `--cpu-experts` none are copied.
- Dead ends on the way there. Batches that read missing experts from host memory in place, as a one-chunk prefill
  does, took ~900 ms and made the rewrite slower than no drafting (17 tok/s). Copying each into VRAM once first:
  ~507 ms, 43 tok/s, held up by PCIe. The CPU computing them instead: ~205 ms.
- Going back after a wrong guess restores the recurrent states and reruns only the recurrences. The result
  is the same to the bit as never having run the wrong tokens (`--check-draft`).
- Q8_0 products for up to 32 tokens use 32-token tiles (`mmq_q8_0_t32`) instead of 64.

## 2026-12-22 — Qwen4: hot experts move into VRAM in the background, a third fewer kernels

Server bench (`bench.py`), IQ4_XS, `--ram-experts --cpu-experts 10`; mean decode tok/s over the two stories
of each run, runs taken in turn on one morning:

| | PR 15 (main) | this | llama.cpp b13368 | runs each |
|---|---|---|---|---|
| 32k q8 | 40.1 | **48.7** | 43.1 | 3 / 2 / 3 |
| 128k q8 | 40.1 | **47.0** | 38.4 | 2 / 2 / 2 |
| 256k q4 | 40.8 | **48.2** | 38.0 | 2 / 2 / 2 |

Prefill (~345-367 tok/s) and VRAM (~11.5 GB) are unchanged. At 32k the llama.cpp and PR 15 runs were taken
in the hour before this one's. In every run the GPU reached 86-87 °C and dropped to 1470 MHz (from ~1980)
part of the way through, which slows all three; that is why llama.cpp and PR 15 are below their 2026-12-17
numbers (44.5 / 40.4 / 40.6 and ~42).

- **Background moves** (`--cpu-experts`; replaces the rebalance every 16 tokens). A kernel picks up to 8
  experts a token that are used more than the least used ones in VRAM, from use counts that fade slowly.
  The copy engines bring them in, and the victims out, while tokens run; a later token boundary commits
  them. Decode never waits for a copy. A ~250-token story uses only ~4,300 of the 10,240 experts and the
  next one ~97% of the same, so misses fall from ~90-127 a token to 25 in the first story and 14 in the
  second. This alone took 32k from 40.1 to ~45.8. `QWEN4_MOVES`, `QWEN4_MOVE_MARGIN` and
  `QWEN4_MOVE_FADE` tune it.
- **About 1,000 kernels a token instead of ~1,550.** A kernel costs ~2 µs of gap in the graph even when it
  does next to nothing. The kernels that make a vector now also write its int8 copy (324 separate launches
  before), small matrices on the same input share a launch, and so do the experts' gate and up. 32k: ~45.1 →
  48.7 in alternating server runs (CLI runs were too noisy to show it).
- Token input and logits go through page-locked memory with one wait a token instead of five. Top-k over
  the 248k vocabulary reads it once in order: 0.56 → 0.09 ms at `top_k` 40.
- CPU dots: AVX-512 VNNI for IQ4_XS, Q4_K and Q5_K, and larger tasks. **No faster on this machine** (39.3
  against 39.2 tok/s with AVX2): the experts come from dual-channel DDR4-2667, and that is the limit.
- The server logs, per request, the model time, misses, moves, CPU time and GPU wait per token.
  `QWEN4_KERNEL_TIMES` prints GPU time per kernel for a CLI decode.
- Checks: after ~2,000 moves, `QWEN4_CHECK_CACHE` finds all 10,240 experts identical to the model file. Mean
  KL against the GPU-only path is 0.028 over 255 forced steps (top-1 95.3%), 0.025 without moves; it was
  0.020 for PR 15 and 0.022 for q8 → f16 KV.
- Tried and dropped: copying the moves with a kernel on the side stream (38 tok/s, it holds up the token);
  bringing misses in inside the token (`QWEN4_ADMIT*`, removed); a split int8/scale layout for Q8_0 weights
  (same 200-240 GB/s: those matvecs are limited by VRAM bandwidth).

## 2026-12-17 — Qwen4: missed experts computed on the CPU (`--cpu-experts N`)

- **`--cpu-experts N`** (with `--ram-experts`; off by default): in decode, each layer's lookup posts
  the experts that are not in VRAM to a job in page-locked memory (their host spots, routing weights
  and the layer input). A CPU thread with an N-thread spin pool computes them from the host copies
  (Q8_K activations, AVX2 dots for IQ4_XS, Q4_K and Q5_K ported from ggml), while the GPU runs the
  shared expert and the experts it holds. A one-block kernel then waits for the CPU's sum and adds it
  in. Nothing crosses PCIe but the 8 KB input and output, and the token stays one CUDA graph. If
  the CPU has not answered within ~1 s, the GPU stops waiting, flags it and uses zeros, and the host
  then turns the mode off. That cannot hang the card.
- Placement: missed experts are no longer swapped in during the token. Every 16 tokens, a rebalance
  step between tokens moves the 8 most used experts still in RAM into the VRAM slots of the least
  used ones. "Most used" counts uses since the last rebalance, halved at each one.
- Server bench (`bench.py`, 4.5k-token prompt), against main, decode tok/s (two stories), prefill, VRAM:

  | | main | `--cpu-experts 10` | prefill | VRAM MiB |
  |---|---|---|---|---|
  | 32k q8 | 36.8 / 38.0 | **42.4 / 41.3** | 362 → 362 | 11370 → 11412 |
  | 128k q8 | 35.5 / 35.4 | **42.0 / 43.0** | 362 → 358 | 11372 → 11370 |
  | 256k q4 | 33.0 / 35.9 | **41.8 / 42.2** | 354 → 357 | 11370 → 11368 |

  For comparison, llama.cpp b13368 on the same card and quant (`-lm dio`, best `--moe-cache-mib`):
  44.5 at 32k, 40.4 at 128k and 40.6 at 256k. The engine is now ahead at long context and ~5% behind
  at 32k. CLI decode (26-token prompt + 256): 33.4 → **44.5** tok/s.
- Threads, from CLI runs: 5 → 37.6, 6 → 39.2, 8 → 41.3–41.8, 10 → 42.4–43.4, 12 → 41.9, 15 → 37.3
  tok/s (8 cores / 16 threads). Rebalance every 2/4/8/16/32 tokens: 39.9 / 41.8 / 43.8 / **44.5** /
  43.3. The hit rate goes from 60% (startup placement) to ~66% within 256 tokens. Misses are now
  ~110 per token instead of 15, but each costs the CPU ~80 µs against ~620 µs over the link.
- Tried and left off by default: bringing misses into VRAM inside the token, on the side stream, lagged
  2–5 layers (`QWEN4_ADMIT`, `QWEN4_ADMIT_EVERY`, `QWEN4_ADMIT_LAG`). It brings the hit rate back to
  94%, but the per-layer stream joins and copies cost more than the misses: 35.7 tok/s at one per layer
  against 39.2 without, and still 39.7 at one per 120 layers.
- Accuracy: the outputs are not bit-identical to the GPU-only path. Mean KL over 255 forced decode
  steps is 0.020 (top-1 95.7%). Running the same check with f32 activations (`QWEN4_CPU_EXACT`) gives
  the same 0.018–0.020, and so does switching only the KV cache from q8 to f16 (0.022, top-1 97.3%).
  So this is how sensitive this model's decode is to any rounding change, not an error in the CPU path.
  New debug switches: `QWEN4_DUMP_LOGITS` / `QWEN4_CMP_LOGITS`.

## 2026-12-17 — Qwen4: unbuffered expert loading; where decode time goes now

- **`--load-mode direct|buffered`**, `direct` by default: routed experts are read from the trunk with
  `FILE_FLAG_NO_BUFFERING` / `O_DIRECT` (through a per-thread aligned buffer), at start-up with
  `--ram-experts` and on misses without it. The 20 GB file no longer fills the OS file cache, which
  on a machine with little free RAM pushes out everything else. Start-up at 32k with `--ram-experts`:
  **22 s** against **200 s** buffered from a cold file cache (25–28 s when the file was already
  cached). Decode and prefill are unchanged.
- **`QWEN4_NO_SWAP`** (measurement only, wrong output) skips the expert copies but keeps the cache's
  bookkeeping. With it, server decode at 32k goes from ~36 to **45.5 tok/s**: about a fifth of decode
  is moving missed experts over the PCIe 3.0 x8 link (15.4 misses per token, each brought in and its
  victim written back).
- **Tried and dropped** (CLI, 26-token prompt + 256 tokens at 32k q8, greedy output identical in every case):
  - skipping the victims' write-back (cache left wrong): 33.4 → 38.3 tok/s, so the write-back costs
    about 13%;
  - overlapping each write-back with the next layer (lagged waits, double-buffered swap lists): no
    change, and neither did fewer copy blocks or not waiting at all. The cost is PCIe traffic in the
    other direction, not the wait;
  - host copies of experts in VRAM, so an evicted one needs no write-back: 3 GB of page-locked copies
    cut write-backs from 15.4 to 13.6 per token, with no speed change. Only as many residents as there
    are spare spots can keep a copy;
  - prefetching the next layer's experts (its router on the current layer's input) on a third stream:
    28.1 tok/s against 33.4. Of 15 experts brought in per token only ~5 were then used;
  - decayed-frequency eviction (upstream's `SP_MOE_EVICT_HL`, half-lives 8–128 tokens): 15.3 misses
    per token against 15.4.
  The write-back overlap and the prefetch are on branch `exp-prefetch-wb-lag`; the host copies and
  the eviction policy are reverted commits in this change's history. llama.cpp v1.2.0's lead (44.5 tok/s
  at 32k with `-lm dio`) comes from computing missed experts on the CPU, which reads them from RAM
  several times faster than this link moves them; that is the remaining lever here.

## 2026-12-09 — Qwen4: repeatable prefill attention, `QWEN4_SERIAL_STAGING`

- **Prefill attention no longer uses `movmatrix`.** On sm_75 its transpose gave lanes 12–15 values
  that changed from launch to launch with the same input. Each tensor-core attention launch had
  7–50 wrong output values, off by up to about 2.8×, so no two runs of a 4k prompt agreed (top
  probability 0.848–0.884). Two warp shuffles now do the transpose; the output is the same on every
  launch and the 4k prefill time is unchanged (9.9 s).
- **Known issue: copies to the GPU during compute.** While a multi-chunk prefill stages experts,
  now and then one value of a block's output or of the residual stream comes out wrong, in a
  different place each run, so a run in 3 to 10 of the 4k prompt still differs. A dummy copy into
  memory nothing reads causes it too, so the staging order is not at fault.
  `QWEN4_SERIAL_STAGING=1` waits for each layer's copies and makes prefill repeatable (10 runs of
  10), at about 14% of prefill speed. Off by default. Details are in `tools/qwen4/README.md`.

## 2026-12-08 — Qwen4: the KV cache lends its unused tail to the expert cache

- **KV cells past the first 4096 become expert slots** until the context reaches them: 620 more
  slots at 128k q8, 680 at 256k q4. They are taken back before any write reaches them; greedy output
  is unchanged. Warm decode in llama.cpp's bench: 256k q4 32.3 → **36.3** tok/s (llama.cpp 34.3), 128k
  q8 34.2 → 36.1, the mean of four fresh servers (35.4–36.9; llama.cpp 35.6). `QWEN4_NO_LEND`
  turns it off.
- The run-to-run prefill variation noted here was mostly the `movmatrix` transpose, fixed on
  2026-12-09 (above). With that fix, `kc eval` (staged arm, 128k q8) scored 74/75 against
  llama-server's 73–74/75.

## 2026-12-08 — Qwen4: run profiles, `qwen4 tune`, PLE read modes

- **`qwen4 tune`** writes a run profile next to the model with compact, balanced and ultra presets
  (32k, 128k, 256k). Each preset's KV type, expert placement and PLE mode are chosen by building or
  timing them on this machine, and the profile records the reasons. `--profile`/`--preset` load it;
  flags override.
- **`--ple-mode read|direct|mmap|ram`** and `--bench-ple`. End to end, read stays the best on the
  Optane: decode 24.7 tok/s against 24.2–24.4 for the others.
- The CUDA context is now destroyed with the model, so several models can be built in one process.

## 2026-12-08 — Qwen4: slot save/restore, clean failure on VRAM overflow

- **`/slots/0?action=save|restore|erase`** with `--slot-save-path`: the kept conversation state goes
  to a file and back, across restarts. A restored 723-token conversation runs its next turn from
  the cache (5 prompt tokens, 0.66 s against 2.8 s).
- **Benchmark against llama.cpp** (its bench workloads, `bench/results.csv`). The engine is ahead on 7
  of the 9 targets: 32k q8 decode 39.2 tok/s (llama.cpp 37.3) and prefill 368 tok/s (359). Warm decode
  at 128k (34.2 against 35.6) and 256k (32.3 against 34.3) is still behind.
- **A context that does not fit stops with an error** before allocating it. The error gives the
  sizes, the largest context that fits, and the `--kv` choice that would help. A failure to
  page-lock host memory is an error now too, not a panic.

## 2026-12-08 — Qwen4: JSON-schema constrained output

- **`response_format`** (`json_schema` and `json_object`), llama-server's `json_schema` and
  Anthropic's `output_format` keep the content to JSON matching a schema.
- A prefix checker accepts or rejects each sampled token. When it rejects one, the pick is made
  among the allowed tokens of the 4096 likeliest.
- Decode under a schema: 20–33 tok/s, against 28.7 unconstrained.

## 2026-12-08 — Qwen4: Anthropic Messages API, stop strings

- **`/v1/messages`** and `/v1/messages/count_tokens`, streaming or not. Tool use, thinking with a
  budget, and stop sequences are mapped onto the chat path, and the output is returned as Anthropic
  content blocks.
- **`stop`** strings on `/v1/chat/completions`.
- **Fix:** a second request after a decode crashed the engine thread. The expert warming after a
  prefill waited on an event last recorded inside the decode graph's capture.

## 2026-12-08 — Qwen4: prefill attention on the tensor cores

- **`attn_prefill_tc`** computes prefill attention with f16 `mma.sync`, for 8 query heads per KV head
  and hd 256, from every KV type. A 4096-token prompt: 11.2–11.7 s → 9.1–9.5 s (about 440 tok/s;
  llama.cpp 359). KL against llama.cpp at 4k: 0.0211 (f16 KV), within routing noise of the f32
  kernel's 0.0208. `QWEN4_NO_TC_ATTN` keeps the f32 kernel.

## 2026-12-08 — Qwen4: KV quantisation, 128k and 256k context, expert size classes

- **`--kv q8|q4`** stores the KV cache as int8 or 4-bit with an f16 scale per 32 values. At 4k, q8
  costs nothing measurable in KL; q4 costs 0.013.
- **The expert cache is split by expert size**: each class has slots and host spots of its own size.
  That gives 17–19% more VRAM slots and less page-locked memory, so 128k (q8) and 256k (q4) contexts now
  start. Decode at 32k: 32.0 → 34.4 tok/s (f16), 34.8 (q8). At 128k: 32.3. At 256k: 31.4.
- **The QSA indexer keeps raw keys in a small ring** instead of one per cell.
- **PLE rows are read through 16 file handles**: Windows serialised the reads of one handle. Per-chunk
  reads dropped from ~150 ms to ~20 ms.
- `--force` decodes given tokens, for comparing runs.

## 2026-12-08 — Qwen4: prefill on the tensor cores

- **Prefill products use int8 `mma.sync`** (sm_75) for Q8_0 and the expert formats: about 10 TOPS
  against 1.5 for dp4a at 256 tokens. `QWEN4_NO_MMA` keeps the dp4a kernels.
- **Experts are staged through a ring**, so the next layer's copies run while the current layer
  computes, and the (token, slot) pairs are grouped by expert on the GPU instead of on the host.
- **PLE rows are read with positioned reads**, not through the 12.8 GB mapping (a page fault per row
  cost about 40 µs); decode benefits too.
- **Decode attention is split** over 16 blocks per head, and QSA selection runs on the device, so the
  decode step stays one CUDA graph past 2k cells. After a 1500-token prompt: 24.5 → 28.7 tok/s.
  Past 2k, decode is bound by expert-cache misses (`expert_swap` is 58% of the step), not attention.
- **The expert cache is warmed after a prefill** with the experts the prompt's last 4 tokens chose:
  decode after a 1500-token prompt 28.7 → 30.7 tok/s.
- **Numbers**: a 2048-token prompt in 5.9 s (347 tok/s; llama.cpp 359), down from 15.0 s. Mean KL
  against llama.cpp 0.0222 (5 × 128) and 0.0208 (4k, PPL 5.2271 against 5.2295). Decode after a short
  prompt 27.4 tok/s.

## 2026-12-08 — Qwen4: batched prefill

- **Prompts are prefilled in batches**: 256-token chunks inside super-chunks of up to 4096, run layer by
  layer, with int8 dp4a matrix kernels, single-kernel GDN/conv/PLE recurrences and an online-softmax
  attention kernel with QSA selection on the device. Missing experts are staged by the copy engine on a
  side stream while the attention half runs, into an arena that decode uses as ordinary cache slots.
- **Numbers**: a 2048-token prompt takes 15.0 s (137 tok/s) against 68.9 s token by token; llama.cpp
  does 359 tok/s. Mean KL against llama.cpp 0.0257 (5 × 128) and 0.0228 (4k). Decode gives up about 50
  cache slots to the arena: 26.4 tok/s against 30.2 on the same day.
- `Gpu::upload` now syncs after its copy and `Gpu::download` before it; without that, WDDM reordered
  pageable copies against side-stream work.

## 2026-12-08 — Qwen4: device-side expert cache, CUDA graphs, an OpenAI-compatible server

- **The expert cache moved onto the GPU.** With `--ram-experts` every routed expert lives either in a
  VRAM slot or in page-locked mapped RAM. A lookup kernel picks LRU victims and a swap kernel moves the
  newcomer in and the victim out (write-back on a side stream), so a layer no longer waits on the CPU.
  Slots are carved from 256 MiB chunks: 3,632 slots and a 96.5% hit rate, against 2,084 slots when each
  slot was its own allocation.
- **The decode step is one CUDA graph**, captured once; the position lives in device memory. Graphs
  are skipped while QSA selection is active (past 2k cells) and with `QWEN4_NO_GRAPH`.
- **Q8_0 matvecs use dp4a** on activations quantised to int8: about 300 GB/s against 210, and mean KL
  against llama.cpp drops to 0.0266 (5 × 128) and 0.0203 at 4k (PPL 5.2264 against llama.cpp's 5.2295).
- **`qwen4 serve`**: `/health`, `/v1/models`, `/v1/chat/completions` (streaming, tool calls, usage,
  timings) in llama-server's dialect (`reasoning_content`, `chat_template_kwargs`,
  `thinking_budget_tokens`). The Qwen4 chat template is rendered in Rust, identical to the Jinja on the
  test cases. The state after each prompt is kept, so a follow-up that extends it skips the shared prefix.
- **Numbers**: decode 35–37 tok/s at short context; Kairos Code fixed a test task through it in 4 turns
  with 72–95% of each prompt cached. Prefill runs one token at a time (about 22 tok/s) and long-context
  decode falls to 17–19 tok/s at 1.3k cells; batched prefill and split-K attention are next.

## 2026-12-08 — Qwen4: a from-scratch forward pass, CPU and CUDA (`tools/qwen4`)

- **New crate `tools/qwen4`**, standalone and not linked into the daemon. It loads Qwen4-35B-A3B
  (`qwen4exp` GGUF, trunk + PLE file) and runs the whole architecture: hyper-connections, Gated DeltaNet,
  gated attention with QSA selection, the 256-expert MoE with a shared expert, and the n-gram PLE block.
  It also has its own byte-level BPE tokenizer, which matches `llama-tokenize`.
- **A CPU reference and a CUDA decoder** (`--features cuda`: PTX from nvcc at build time, driver API at
  run time, `raw-dylib` imports from nvcuda.dll so there is no import library to find). Experts are
  paged into an LRU cache of VRAM slots. `--ram-experts` holds them in page-locked RAM, falling back
  to ordinary RAM past the driver's pinning limit (about 15 GB here).
- **Checked against llama.cpp b13024.** On 5 × 128 tokens, mean KL is 0.027 against llama.cpp's CUDA
  build, the same as llama.cpp's own CPU build (0.026). At 4k context, QSA selection costs 0.005 PPL
  against dense attention.
- **Decode: 32.7 tok/s on the 2060** (92% expert-cache hits), against llama.cpp's 37.3. The rest of the
  gap is CPU launch overhead around each layer's routing sync. Findings on the way:
  - matvec loads have to be warp-contiguous (2.4× on Q8_0);
  - IQ4_XS's 16-entry table must not live in `__constant__` memory (2.6× on the expert matvec);
  - expert misses read through the file mapping on a USB SSD ran at 0.7–1.2 GB/s against 10 GB/s from RAM.

## 2026-11-30 — span steering: an attention bias on marked spans (off by default)

- **`/v1/chat` takes `attn_spans` and `attn_span_heads`.** For queries after a span, keys inside it
  get `+beta` on their post-scale attention logit, in the global layers only (`win < 0`), in the
  query heads listed (empty = all). A span is a marker the caller wraps around message text
  (`\u{E000}span:NAME\u{E001}` ... `\u{E000}/span:NAME\u{E001}`, stripped before tokenizing; the marked
  message is encoded piece by piece so offsets are exact) or explicit `start`/`end` token offsets.
  Up to 8 spans. Resident-cache chat only; refused on a byte-exact turn (those kernels are exact
  integer and do not take it).
- **beta is capped**: `SP_ATTN_SPAN_BETA_MAX`, default 3, clamped to 4. Measured (Gemma4-Research
  A02, 26B-A4B, all 10 global heads): beta 2 coherent and visibly more persona-file-driven; beta 4
  leaks channel tokens, loops and copies the span into replies.
- **Every kernel the served paths can reach takes it** through one helper, `g4_sb_add`: decode
  tiled, tiled_v2, flat and split-K; prefill from, from tiled, from tiled_v2, the cold `k_attn` /
  `k_attn_v2`, and the GEMM path's softmax (`k_pf_softmax`, which gained an `h0` argument). The
  span table lives in `__constant__` memory, written only between turns, so segment graphs replay
  correctly. With no spans, `g4_sb_add` returns the score untouched; beta 0 adds +0.0f.
- **`sp-daemon --span-bias-selftest`** runs every one of those kernels on random data, no model:
  beta 0 is bitwise the no-span output, beta 2 matches a CPU reference softmax, SWA layers and
  masked heads are bitwise untouched. 39/39 on the 2060.

## 2026-11-27 — the flat attention kernel can no longer serve a failed launch

- **`build-release.bat` always relinks.** `build.rs` does not watch the CUDA kernel library, so a release built after a kernel change could have shipped the old kernels. It now cleans the daemon crate first; dependencies stay cached.
- **`SP_G4_ATTN_TILE=0` above Pmax 12096 now gets the tiled kernel, said once.** The flat
  decode-attention kernel keeps one float per position in shared memory, and CUDA allows 48 KB
  per block (static included) unless you opt in, which the engine never did. At Pmax 12288 (exactly
  48 KB of scores) and above, every launch failed with `cudaErrorInvalidValue`. The daemon logged
  `FLOAT ATTN LAUNCH FAILED` once and went on decoding from stale attention output: on the
  26B-A4B at Pmax 20000, "17 plus 73421 is 42". Every flat call site whose shared size scales
  with positions (the decode dispatch, the per-step paths, the suffix and comb prefill) now asks
  `g4_attn_tile_for(bytes)`. Where the flat kernel fits it is unchanged, byte for byte.
- **Segment graphs (`SP_G4_SEG_GRAPH=1`) skip the flat ring kernel.** With `SP_G4_ATTN_TILE=0` and
  a ring, the SWA layers run `k_attn_decode_ring_T`, whose context length is a host launch
  argument. A captured graph replayed one token's context for every later token: at Pmax 12096
  it answered "[laugh] [laugh] [laugh]", and correctly without graphs. That combination now takes
  the per-step path and says so once.
- Found from the harness side (Kairos 0.8.97). The shipped `sp.toml` had `attn_tile = 0`, and
  the harness door (`serve.py`) refuses both combinations for binaries released before this one.


- **No build-machine path in the binary.** The live-episode fallback and the nightshift capture
  located `<engine>/_nightshift_live` with `env!("CARGO_MANIFEST_DIR")`, which baked the build
  machine's checkout into the executable. `nightshift_root()` now finds it at runtime from the
  running executable: the crate's grandparent when the binary is in a target dir under the crate
  (the same folder as before, and a unit test holds that), otherwise beside the executable.
  `build-release.bat` builds into `target-release` with the build paths remapped out.
- **`sp_transcode` ships again** (`tools/sp_transcode/`, built by `build-transcode.bat`). It
  converts a GGUF into the `.sp-model` + `.sp-tokenizer` pair this daemon loads, and this repo
  had been missing it. It is the 2026-09-02 source (`--q4b`, gemma4-MoE detection, `--stream`),
  now built against the math core alone. Checked: the HauhauCS 26B-A4B GGUF converted with
  `--q4b --stream` reproduces the served `.sp-model` byte for byte, except a 16-byte header
  field (the creation timestamp and its checksum). The tokenizer is byte-identical.
  `tools/sp_transcode/README.md` has the flags.
- **`/v1/score`** (2026-11-22): teacher-forced log-probs for eval harnesses. For each position
  it gives the log-prob of the true next token, its rank, the entropy and optionally the top-k,
  from the per-token decode step. It runs on its own scratch cache (the resident cache is
  untouched), under the same deadline and prompt cap as `/v1/oneshot`. It is deterministic
  across runs and agrees with llama.cpp b11963.
- **`SP_G4_EXPERT_MASK`** (2026-11-23, research knob, off): a file of `layer expert` pairs the
  router may never select. The one selection point (decode and batched prefill) skips them and
  renormalises the survivors. Set but unusable is fatal. In 1,010,640 selections, 0 hit the 88
  masked experts; with the knob unset the output is byte-identical.

## 2026-10-20 — decode attention, the CPU and the cache, then prefill

All bench numbers: 4,204-token prompt, greedy, a fresh daemon per arm, interleaved rounds.

### Decode

- **Split-K decode attention** (`SP_G4_ATTN_SPLIT`; 1 serves, 2 = parity). Flash-decoding: the
  grid is (KV head x position chunk), each block serves every query head of its KV head (each
  K/V row is read once), the softmax is a warp-shuffle reduction, and a combine merges the
  chunks. It replaces one block per query head (16 blocks on a 30-SM card, softmax on thread 0).
  Graph-safe: fixed grid, chunk derived from the device position.
  - parity relL2 <= 1.9e-06 at 4.2k and 9k depth, 1.4e-06 with the SWA ring armed;
  - decode 36.6 -> 32.8 ms/token at 4.2k, 63.2 -> 55.1 ms/token at 9k;
  - greedy output moves at near-tie words (a reduction-order change).
- **CPU expert threads 2 -> 4** (`SP_G4_MOE_CPU_THREADS`), 3 rounds, n=9: 30.83 -> 29.30
  ms/token, 4 winning every round; 6 is no better than 4. Output identical.
- **Expert cache 5.5 -> 6.0 GB** (`SP_G4_MOE_CACHE_GB`), 3 rounds, n=9: 30.05 -> 28.19 ms/token,
  winning every round. A 5k-token one-shot still fits; **6.5 GB does not** (the first batched
  prefill is declined on VRAM). Output identical.

### Prefill

- **Prefill copy overlap** (`SP_G4_MOE_OVERLAP_PREFILL`, needs `SP_G4_MOE_OVERLAP`). nsys showed
  a prefill's expert copies (4.4 s of 14.3 s) overlapping **0.0 s** of compute: the copy-stream
  pipeline was decode-only. It now runs for the batched prefill too (`G4_MOE_OVL_MAX` 32 -> 128).
  4.2k prefill 16.43 -> 13.95 s (n=9), output byte-identical in 27 runs. `SP_MOE_BUCKET_PIN` on
  top of it cancels the gain.
- **Prefill attention as tensor-core GEMMs** (`SP_G4_ATTN_PF_GEMM`; 1 serves, 2 = parity).
  S = QK^T as a batched fp16 GEMM (fp32 accumulate), a masked fp32 softmax, then O = PV, per
  block of queries and per KV head, on all three prefill attention paths.
  - 4.2k prefill 13.79 -> 6.49 s (n=9); 9k with the ring 40.7 -> 13.6 s (3.0x); a 5k one-shot
    18.2 -> 8.4 s;
  - parity relL2 <= 5.7e-04 (Q and P are fp16 operands, the precision `SP_G4_GEMM_F16`
    already accepted);
  - peak VRAM +~90 MB, in one shared scratch pool capped at 64 MB for S + P;
  - greedy output moves at near-tie words (identical at 9k over 64 tokens).
- **Eight-wide Q4 -> fp16 dequant** (`SP_G4_DEQ_H8`; 1 serves, 2 = bitwise parity). The prefill
  weight GEMMs dequantise each expert first; the old kernel ran one thread per weight at
  ~74 GB/s. This one takes 8 weights per thread (one code load, one scale, one 16-byte store),
  with the same arithmetic per weight, so the output is bit-identical by construction.
  4.2k prefill 6.40 -> 5.95 s (n=9, 3 rounds), a 5k one-shot 8.3 -> 7.7 s; bitwise parity 0 of
  2.69e11 weights differ over 86,001 calls; the output hash is identical in every run.

### 2026-10-21

- **The prefill lane** (`SP_G4_MOE_PF_LANE` = N slots). During a batched prefill, misses evict only from
  the top N slots of the expert cache, never from the layer being resolved, while empties fill first. The rest
  of the cache, what decode warmed, holds still across chunks. 256 slots, 3 rounds, n=9: 4.2k prefill
  5.96 -> 5.40 s, and **the decode right after it 34.3 -> 26.8 ms/token**. Output identical. 512 slots is
  worse on prefill.

### Measured and not built

- **Cross-layer prefill prefetch** (`SP_G4_MOE_PREFETCH_PREFILL`, test-only, built 2026-10-21): copy layer
  L+1's non-resident experts during layer L. Output unchanged, but **slower** (4.2k prefill 5.73 -> 6.45 s):
  it copied 32.6 GB instead of 23.4 GB, because a prefill chunk cycles ~3,600 experts through a 1,925-slot cache
  and every speculative copy evicts a later hit. With prefill now copy-bound on an x8 link, bytes matter
  more than overlap.

- **The GPU link is PCIe 3.0 x8** on this machine (`nvidia-smi` `pcie.link.width.current = 8`,
  max 16). A pinned 3.35 MB expert copy is 0.54 ms (6.16 GB/s, `tools/moe_cpu_bench/xfer_bench.cu`).
  Every miss upload and prefill copy pays it.
- **Apex-style load-aware miss assignment** (CPU-compute low-load misses, copy high-load ones):
  break-even n* ~= 190 tokens at x8 (CPU 0.16 ms per expert at 4 threads plus ~5 us/token,
  estimated). 70-85% of a prefill's staged experts sit below it, but they are 20-40% of the work.
  With the copies now overlapped, what is left to win is small; deferred.
- **Next-layer prefetch** (`SP_G4_PF_ORACLE`, test-only instrument): layer L+1's router applied
  to layer L's attention output predicts L+1's misses. The predicted top-8 covers ~60% of misses
  at ~31-37 uploads/token (two-thirds unused); a probability threshold of 0.02 covers ~50% at
  ~19 uploads (44% useful). Worth ~1.5 ms/token at most; not built.
- **Host-free layer P2** (`SP_G4_HF_P2`, off): correct (15,360 layers served, 0 fallbacks) but
  not faster (24.7 vs 26.6 tok/s). The host tail it targeted turned out to be mostly CPU expert
  compute (~7 ms/token at 2 threads), not round-trip overhead. Paused after P2.3.

## 2026-10-19

- **Against llama.cpp 0.7.0's `--moe-cache-mib`:** this engine is 1.30-1.37x faster at every
  cache size; `llama.cpp -ncmoe 14` (no cache) was 1.17x ahead on decode at 34.4 tok/s and 1.36x on
  prefill. See `STATUS.md`.
- **The batched fallback** consumes the pending CUDA error, so a declined batched prefill no
  longer poisons the next call; VRAM budget (DXGI) and commit-headroom lines are logged at each
  batched prefill.
