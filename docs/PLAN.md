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

## Phase 5 - close the gap

Whatever Phase 2 leaves short. Candidates, in order of expected payoff: two-GPU layout for
resident 5 x 512K KV; drafter choice per workload (DFlash 2 vs MTP); n-gram table in RAM
(`--ple-io ram`, 10.7 GiB locked - measure swap pressure first, Strata lost 5.7x that way).

## Evaluated and rejected (do not retry)

- **Writing the engine from scratch on Inkling's scaffold** (the original Phases 2-10).
  Superseded 2026-12-12 by the Basalt extract: weeks of kernel work for a model Basalt
  already runs on this hardware.
- **HuggingFace `cuda-kernels` skill** (github.com/huggingface/kernels). Tried 2026-12-12,
  removed. It requires kernel-builder, the Python limited API, `torch` bindings and Nix; this
  engine has none of them. Its guides cover sm_90/80/75, not sm_120.
