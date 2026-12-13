# Build plan

**Target:** 5 concurrent agents, 512K context each, 100-150 tok/s per agent (500-750 tok/s
aggregate), usable from Claude Code, with Strata's terminal monitor for statistics.

**Starting point (2026-12-12):** a Qwen4-only extract of Basalt (MIT) at upstream `8803663`.
The original plan below Phase 1b - writing hyper-connections, gated delta-net, QSA, PLE,
MoE and MTP kernels from scratch on Inkling's scaffold - is superseded: Basalt already
implements all of them for this model on sm_120. The work is now to run it, measure it
against the target, and close whatever gap remains.

## Done

- **Phase 0 - harness.** `tools/bench.py` (acceptance gate), `tools/compare.py` (vs Strata),
  architecture read from the real `config.json`, Strata baseline in `PERFORMANCE.md`.
- **Phase 1a - private toolchain.** uv, cmake 4.4.4, ninja 1.13.2, CUDA 13.4.92 inside the
  repo, pinned in `runtime-manifest.json`. sm_120 kernels build and run; 1700 GB/s measured.
- **Phase 1b - load plan.** `tools/inventory.py`: 64,361 tensors in 33 shards, all claimed;
  `layer_types` verified against the weights. Found the trunk `hyper_connection_mixer`.
- **Checkpoint.** `Qwen/Qwen4-35B-A3B-FP8` revision `96ea0a8`, 60.2 GB, downloaded.
- **Basalt extract.** 1,112 C++/CUDA files chosen from the compiler's dependency records of
  a Qwen4-only upstream build; the Python import closure of server and converter; the data
  files the engine refuses to start without. Builds clean (1,025 steps). Server tests 1815
  passed, converter 282 OK, C++ 137/138 cpu and 171/174 gpu (the three failures also fail on upstream here);
  two-GPU tests pass with both cards.

## Phase 1c - convert the checkpoint

Recipe: [model-file/qwen4-35b-a3b.md](model-file/qwen4-35b-a3b.md), from our FP8 checkpoint.

- Only the MoE experts are FP8 in the checkpoint (block-wise 128x128, `weight_scale_inv` is a
  reciprocal); everything else is BF16. The converter dequantises the experts and rounds them
  to NVFP4 - one more rounding than Basalt's published pack, which starts from BF16.
- Fast path needs PyTorch with CUDA (`--expert-device cuda`); calibrated experts need vLLM
  (`qwen4_expert_stats.py`). Without them: CPU rounding, uncalibrated - slower, lower quality.
  Decide which before converting.
- Optional DFlash 2 drafter: `RadixArk/Qwen4-35B-A3B-Dflash2` (separate download); the MTP
  drafter comes from the checkpoint itself.
- **Settle the hyper-connection test failures first.** `hc8_parity` (FP8 hyper-connection rows
  vs BF16, just past tolerance) and `prefill_hc_up_mix_test` (fused prompt kernel not bitwise
  equal to the two-step path) fail here on untouched upstream too. Likely CUDA 13.4.92 code
  generation; confirm with the CUDA version Basalt's CI uses before trusting `--hc-fp8`.
- **Gate:** `tools/convert/verify_pack.py` passes; `bin/basalt serve` starts and answers.

## Phase 2 - measure against the target

Fix `tools/bench.py` first: it sends all 5 requests the same prompt (the per-request text is
at the end), so prefix reuse shares the whole 512K and inflates the result; and it counts SSE
chunks as tokens, which undercounts when a drafter sends several tokens per chunk.

- `bench.py --concurrency 5` at 1K and at 500K prompt tokens, distinct prompts per stream.
- One GPU and two (`gpu-mode peer` / `split`); `--kv int8` vs `nvfp4`; `--kv-resident` if
  5 x 512K does not fit (KV is ~31 GB at int8, ~18 GB at NVFP4, beside the weights).
- Same scenarios against Strata with `tools/compare.py` (start Strata only for the run).
- **Gate:** `per_stream_tok_s_median >= 100`, `ok == 5`, at both 1K and 500K.

Budget note from the review: per stream and token, the delta-net state is 120 MiB of traffic
and at 512K the indexer reads another ~160-320 MiB; across 5 streams that is ~1.4-2.2 GiB per
decode step that batching cannot amortise. Basalt's published 383 tok/s at 500K is
single-stream; the 5-stream figure is the open question.

## Phase 3 - Claude Code

**Status 2026-12-13: passed** for `claude -p` sessions (multi-tool, streaming, 5 at once, ~200K context each,
through a tailnet name too); prefix reuse 79-99% per turn. See [RESULTS.md](RESULTS.md#claude-code-end-to-end).
Open: the interactive app by a person, and sessions near 512K.

The server already speaks the Anthropic API (`/v1/messages`, `count_tokens`, and the
`/v1/v1/messages` alias). To verify:

- Client env: `ANTHROPIC_BASE_URL=http://127.0.0.1:8002` (no `/v1`), `ANTHROPIC_AUTH_TOKEN`,
  `ANTHROPIC_MODEL` and `ANTHROPIC_DEFAULT_{OPUS,SONNET,HAIKU}_MODEL` and
  `ANTHROPIC_SMALL_FAST_MODEL` = `qwen4`, `CLAUDE_CODE_MAX_CONTEXT_TOKENS=524288`,
  `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`.
- Prefix reuse across turns is essential: Claude Code resends its system prompt and the whole
  conversation every turn. With 30 recurrent layers that needs recurrent-state snapshots per
  slot, not only KV paging; Basalt's conversation store (`src/core/conversation_store.cpp`)
  is where to confirm it holds at 512K x 5.
- **Gate:** the `anthropic` SDK streams a reply and a tool call; `claude -p "list the files
  here and summarise README.md"` completes a multi-tool session; a second turn's prompt read is
  a fraction of the first's.

## Phase 4 - statistics in Strata's terminal monitor

`strata monitor --url http://127.0.0.1:8002` reads `/health`, `/status` and `/metrics` (fields:
`strata_cli/overview.py` `build()` in Strata). Basalt forked Strata's server and serves those
routes, but the schemas have diverged since; check, and adapt the server's `/metrics` where
Strata's monitor falls back.

- **Gate:** `strata monitor --url http://127.0.0.1:8002 --once --json` renders every view with
  no fallback while `bench.py --concurrency 5` runs.

## Phase 5 - make the fork faster than Basalt (started 2026-12-12)

The engine is a Qwen4-only fork of Basalt; until this phase its compute code is Basalt's, unchanged. This phase makes
it our own: changes aimed at one workload - 5 agents, 512K each, one RTX 5090 plus at most 10 GB of the second card -
each one kept only if it measurably beats unmodified Basalt and costs no quality.

### Where we start (measured, GPU 0 only, published NVFP4 pack)

| | ours = Basalt 8803663 | Strata 0.2.29 |
|---|---:|---:|
| 5 x 1K, per agent | 380 tok/s | 39.5 tok/s |
| 5 x 468K all decoding, per agent | 149 tok/s (min 124) | (running) |
| cold 5 x 468K, last first token | 83 s (prompt read ~29K tok/s, one at a time) | |

What the long-context run shows: the KV pool grows on the card and pushes experts to RAM; 16-19% of routed experts
then miss the card and run **on the CPU** (`hit=81-84%`, `pcie=0%`). At 1K every expert is on the card.

### Results so far (GPU 0 only, per agent median / min, tok/s; raw files in `results/suite/`)

| | S1 5x1K | S2 5x1K code | S3 cold 5x468K first token | S4 5x468K | S5 5x510K |
|---|---:|---:|---:|---:|---:|
| Strata 0.2.29 | 39.5 / 38.5 | - | 845 s / 1,405 s | 1.1 / 0.6 | - |
| Basalt 8803663 | 330 / 292 | 323 / 314 | 47 s / 79 s | 151 / 123 | 123 / 107 |
| ours, as Basalt | 333 / 322 | 311 / 298 | 47 s / 80 s | 149 / 137 | 114 / 107 |
| Basalt 8803663 `--kv-resident 262144` | 316 / 312 | 283 / 280 | 49 s / 81 s | 191 / 174 | 180 / 163 |
| ours, E1 `--kv-resident 131072` | - | - | 51 s / 84 s | 176 / 157 | 177 / 153 |
| ours, E1 `--kv-resident 262144` | 315 / 278 | 292 / 266 | 50 s / 82 s | 192 / 165 | 191 / 157 |
| **ours, E1 + C1 (index scores, XorTree)** | 336 / 321 | 295 / 256 | 49 s / 81 s | **198 / 173** | **200 / 176** |

E1 keeps 262,144 cells of each agent's KV on the card and the rest in pinned RAM: every routed expert stays on
the card (hit 100%, against 74-80% at S5 without it), for about 5% at short prompts. It is the one-card
configuration from here on, for Basalt too: the Basalt row with the same flag is the baseline the changes below
are judged against.

**C1 - indexer block scores (our first code change).** The decode profile at 5 x 510K put 29% of a window
(3.87 of 13.3 ms) in the QSA layers' indexer block scores, which at 15 rows took twice the 5-row time for the same
keys: every (row, head) dot product ran its own 5-shuffle butterfly. `block_scores_seg_kernel` now reduces eight
rows' 32 dot products in one transposed butterfly (31 shuffles instead of 160); the sums are the plain butterfly's
bit for bit (`qsa_seg_scores_bench` pins the scores' hash, `qsa_seg_parity` passes). 413 -> 293 us a layer at 510K.

### B - the benchmark (every engine, every change)

`scripts/bench_suite.sh ENGINE` runs, against one server on **GPU 0 only** (`CUDA_VISIBLE_DEVICES=0`) - every
engine, every comparison:

| id | scenario | reported |
|---|---|---|
| S1 | 5 x 1K word prompts, 1K out | per-agent median/min, aggregate |
| S2 | 5 x 1K **code** prompts (this repo's sources), 1K out | same - drafting behaves as for Claude Code |
| S3 | 5 x 468K cold, 1 token out | TTFT median/max, wall time |
| S4 | the S3 contexts again, 2K out, all decoding | per-agent median/min, aggregate, expert hit |
| S5 | 5 x ~510K (full context) as S3+S4 | fits or not; per-agent |

Engines: **ours** (this tree), **Basalt** (upstream `8803663`, `third-party/basalt/bin/basalt`, same pack and flags),
**Strata** (its own pack, GPU 0 only, `--parallel 5`). Distinct seeds per run; each scenario run twice, second reported.

### P - profile before changing anything

- Decode window at S4: split GPU time (kernels, `nsys`) from CPU expert time; how much of a window waits on the CPU.
- Prompt read at S3: kernel time by stage, against the card's FP4/FP8 tensor-core peak.

### I - candidate improvements, in order of expected payoff

Everything runs on GPU 0 alone first; the second card's 10 GB is the last step, used only for what one card
cannot reach.

1. **No expert on the CPU at long context, one card.** First Basalt's own `--kv-resident` (KV past N cells per
   agent in pinned RAM, only the selected pieces streamed; Basalt measured 7-9% slower than resident at 500K):
   every expert stays on the card. Then our own: placement that sizes KV and experts for 5 x 512K up front
   instead of evicting experts as KV grows.
2. **Prompt read throughput** (cold start): whatever the S3 profile shows - chunk size, attention/indexer
   kernels at long context, overlap of the n-gram table reads.
3. **Drafting for code and tool calls:** DFlash 2 vs MTP per S2, draft length.
4. **Decode kernels** that the S4 profile ranks first.
5. **Last, and outside the comparison: the second card, at most 10 GB** (`--gpu-mode peer`, capped with
   `peer-reserve-mib`), on top of the best one-card setup: what it adds at S4/S5, reported on its own. The
   benchmark against Basalt and Strata stays one card.

Rule: a change is kept only if S1-S4 are not worse than Basalt and the one it targets is better, and the quality
suite (`docs/precision/quality-suite.md`) shows no KLD regression; otherwise it is reverted. Results go in
`docs/PERFORMANCE.md`, Basalt and Strata beside ours.

## Evaluated and rejected (do not retry)

- **Writing the engine from scratch on Inkling's scaffold** (the original Phases 2-10).
  Superseded 2026-12-12 by the Basalt extract: weeks of kernel work for a model Basalt
  already runs on this hardware.
- **HuggingFace `cuda-kernels` skill** (github.com/huggingface/kernels). Tried 2026-12-12,
  removed. It requires kernel-builder, the Python limited API, `torch` bindings and Nix; this
  engine has none of them. Its guides cover sm_90/80/75, not sm_120.

### Profile after C2 (2026-12-13, GPU 0, 5 agents)

Where a decode round goes, from `--profile` (512K) and an Nsight Systems trace (32K, kernel time exclusive of the
PDL overlap; `WRAP="nsys launch ..." scripts/suite_engine.sh`):

| part | 32K, us a round | 512K, ms a window | note |
|---|---|---|---|
| routed experts (gate_up_tma + down_tma) | 2,690 | 3.2 | about the time the selected experts' NVFP4 weights take to read |
| dense projections (dense_sk*, q8p chain, bf16 mmvf) | 2,170 | (in the stages below) | |
| GDN core (fused chain: qkv/z, conv, recurrence, norm, out-proj) | ~1,100 | 1.9 | profile names it "out-proj" |
| QSA indexer block scores (C1, C2) | 230 | 2.8 | 1.2 TB/s of the card's ~1.8 |
| output head (int8 GEMM over the vocabulary) | 314 | 0.34 | bandwidth bound |
| drafter (DFlash2, 6 small layers + head), GPU between windows | ~1,200 | 1.2-1.4 | serial: the next window needs its drafts |

- The 1.2-1.4 ms "between windows" is the drafter's GPU time (host timers: `draft_end`, the first wait, 1.1-1.3 ms;
  planning, accept, emit and commit together under 0.1 ms). The GDN commit (0.46 ms) already runs beside it.
- Tried and dropped: prefetching the next key block in `block_scores_seg_kernel` (registers: 581 vs 274 us).
- The 256K dip in the first sweep was one slow run (repeats: ours 239/199/200 vs Basalt 221/201/182).

Next candidates, by size: the drafter's 1.2 ms (fewer launches, or overlapping it with the GDN commit and the next
window's input staging); the indexer at 512K (2.8 ms, 0.6 TB/s short of bandwidth); the dense projections at 17 rows.

### C3: BF16 pooled indexer keys (2026-12-13, kept)

The indexer's pooled keys move from FP32 to BF16 everywhere they are written, stored, copied and read, and
`block_scores_seg_kernel` gives each key block one lane (a run of up to four rows of a slot shares one read of the
256-byte row, loaded into registers in one go; work items are (run, block) pairs so short contexts fill the card).
Kernel 272 -> 135 us a layer at 5 x 510K; serving 512K 145 -> 174 tok/s per agent; next-token loss unchanged within
noise at 32K-508K. Details and every run: [RESULTS.md](RESULTS.md#c3-before-and-after).

Lessons: a key-row layout without whole-row register loads thrashed L1 (232 us, slower than C2's tree); 64-bit
division in the item loop was not the cost. An A/B whose text comes from the working tree changes under you: the
corpus is now pinned to a commit.

Next quality checks for this change, if wanted: a long-range retrieval test at 128K-512K before / after, and the
share of selected blocks that differ between FP32 and BF16 scores on real keys. Next speed candidates are unchanged:
the drafter's ~1.2 ms a round, then the dense projections.
