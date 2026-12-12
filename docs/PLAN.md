# Build plan

Honest scope note: the kernel layer below is **weeks of specialist CUDA work**, not an
afternoon. It is laid out in dependency order so each phase is independently testable
against a reference, and so the project can be abandoned cheaply if a phase misses.

Reference for correctness at every phase: the HF `transformers` implementation
(`Qwen4MoeForConditionalGeneration`, `transformers>=5.26.0.dev0`) run on CPU/BF16 for
small shapes, compared tensor-by-tensor. This mirrors `inkling-src/tools/inkling_ref.py`.

## Phase 0 - skeleton and harness (done)
- Project tree, build presets, `tools/bench.py` acceptance gate.
- `docs/ARCHITECTURE.md` from the real `config.json`.
- Baseline numbers recorded in `docs/PERFORMANCE.md`.

## Phase 1a - private toolchain (done)
- `scripts/install.sh`: uv, cmake 4.4.4, ninja 1.13.2, CUDA 13.4.92 inside the repo.
- Pinned in `runtime-manifest.json`. Nothing system-wide.
- `native/apps/bench/main.cu`: measures achievable bandwidth and a PLE-style
  90 B scattered row gather.
- **Gate met:** an `sm_120a` kernel builds and runs on the box; 1700 GB/s measured.

## Phase 1b - load plan from checkpoint metadata (done)
- `tools/inventory.py` reads `config.json` + `model.safetensors.index.json` and proves
  every tensor is claimed by a subsystem the engine knows how to build.
- Needs only ~7 MB of metadata, not the 60 GB of weights.
- **Gate met:** 64,361 tensors in 33 shards, all claimed; `layer_types` verified against
  the weights (10 full attention at 3,7,...,39; 30 linear).
- It immediately found a real gap: a trunk-level `hyper_connection_mixer`
  (`hc_norm`, `input_mix_weight_down/up`) distinct from the 40 per-layer
  hyper-connections. Missing it would corrupt every output silently.
- Output: `docs/load-plan.json`.

## Phase 1c - safetensors reader
- Actually read the FP8 shards and quantise to the engine's weight format.
- Requires the 60 GB download; blocked on that, not on design.
- **Gate:** tensor shapes and dtypes match the plan emitted by Phase 1b.

## Phase 2 - dense path, one full-attention layer
- `kernels/dense/gemv` for hidden 2048, and the GQA attention for `head_dim` 256,
  2 KV heads.
- mRoPE with `mrope_section` [11,11,10], `partial_rotary_factor` 0.25.
- **Gate:** logits match the HF reference within tolerance for a 1-layer slice.

## Phase 3 - hyper-connections
- 4 residual streams, `hc_lowrank` 256, sigmoid output gate.
- **Gate:** 4-layer slice matches reference. This is a correctness cliff - get it wrong
  and everything downstream drifts silently.

## Phase 4 - gated delta-net linear attention (30 of 40 layers)
- Recurrent state, fp32 SSM, conv kernel 4, 16 K-heads / 32 V-heads at 128 dim.
- **Gate:** full 40-layer forward matches reference; this is where most of the model is.

## Phase 5 - MoE, 256 experts x 8 active
- Routed GEMV with `moe_intermediate_size` 512 plus the shared expert.
- **This is the throughput phase.** Design for batch from the start: one weight pass must
  serve all active slots, or the aggregate stays flat like the baseline (196 -> 208).
- **Gate:** `bench.py --concurrency 5` aggregate > 400 tok/s at 1K context.

## Phase 6 - PLE n-gram table
- 160M rows, 90 B each, 20.3 GiB at Q8_0.
- Hot rows resident in VRAM, cold fetches batched and overlapped with compute.
- Do **not** mlock the whole table (see PERFORMANCE.md - 5.7x regression).
- **Gate:** no regression in aggregate tok/s with PLE enabled.

## Phase 7 - QSA sparse indexer
- `indexer_budget` 2048, compress ratio 4. Cuts what the 10 full-attention layers read,
  which is what keeps 512K affordable.
- **Gate:** needle-in-haystack correct at 32K, 128K, 512K.

## Phase 8 - KV cache, 5 slots at 512K
- int8 KV, 5.16 GiB per slot at 512K. Five slots = 25.8 GiB.
- On one 32 GB card this must stream; across two cards it can be resident.
- **Gate:** 5 slots x 512K allocated, no OOM, needle correct per slot.

## Phase 9 - MTP drafter
- 1 layer, measured worth ~+45% decode on the baseline (133 -> 191 tok/s).
- Per-slot draft verification in the batch window.
- **Gate:** per-stream >= 100 tok/s at 5 concurrent. **This is the project target.**

## Phase 10 - serving
- Reuse ingine's OpenAI-compatible server and SSE streaming.
- Chunked-prefill continuous batching so a long prompt does not stall other slots.
- Qwen4 chat template, `<think>` parsing, tool-call parsing.

## Optional - two GPUs
Not needed for the throughput target (see roofline), but a layer split across two cards
makes 5 x 512K KV **resident** instead of streamed, which should lift deep-context decode
above the baseline's 136.6 tok/s at 510K. Note the reference engines both fail here:
Strata's auto-placement refuses to split a model that fits one card, and magnitude
excludes `HyperConnections(LowRankGated)` from its sharded path entirely.

## Optional - vision
`Qwen4-35B-A3B-Vision`, 27 blocks, out 2048. Text-first is a valid v1.

## Evaluated and rejected (do not retry)

- **HuggingFace `cuda-kernels` skill**
  (github.com/huggingface/kernels, `kernel-builder/skills/cuda-kernels`).
  Tried 2026-12-12, removed. Its hard constraints contradict this engine: kernels must
  build with kernel-builder against the Python limited API (ABI3), bind through
  `TORCH_LIBRARY_EXPAND` in `torch-ext/`, depend on `torch`, and build under Nix - while
  this is a standalone C++ server with no Python or PyTorch at runtime. Its optimisation
  guides cover sm_90/sm_80/sm_75 only, not sm_120a, and its scripts are all
  diffusers/transformers integration. What remained useful was a handful of standard
  CUDA idioms (vectorised `__nv_bfloat162`/`float4` loads, warp-shuffle reductions)
  that are in NVIDIA's own programming guide - not worth carrying a skill whose
  guidance points at the wrong build model.
  Note also: its headline result is 2.67x on RMSNorm in isolation but 1.06x end-to-end,
  a reminder that this project's gap is in MoE batch amortisation, not micro-kernels.
