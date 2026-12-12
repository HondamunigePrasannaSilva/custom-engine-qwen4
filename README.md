# custom-engine-qwen4

A custom CUDA inference engine for **Qwen4-35B-A3B**, in the shape of
[inkling-2-mini-abliterated-ingine](https://github.com/HondamunigePrasannaSilva/inkling-2-mini-abliterated-ingine),
targeting **5 concurrent agents at 512K context, 100-150 tok/s each**.

> **Status: Phase 0 — scaffold and analysis. No kernels are implemented yet.**
> What is here is the project skeleton, the architecture read from the real checkpoint,
> a roofline feasibility study, a measured baseline from the box this targets, and a
> phased plan with per-phase correctness gates. See [docs/PLAN.md](docs/PLAN.md).

## Why build this

The existing options on a 2x RTX 5090 box all fall short of the goal:

| | 5 agents x 512K? | aggregate tok/s | blocker |
|---|---|---|---|
| **Strata** 0.2.29 | yes | **208** | aggregate does not scale with batch; no chunked-prefill continuous batching; auto-placement refuses to use the second GPU |
| **vLLM** 0.36 nightly | no | not measured | KV is VRAM-resident: 5 x 512K needs ~27 GB and only ~18 GiB is free after weights |
| **magnitude** 0.3.26 | no | not measured | cannot shard Qwen4 across two GPUs (`HyperConnections(LowRankGated)` excluded from its sharded path); never verified above 512K |

And the headroom is real. Measured on this box, Strata reaches **17.3% of the
single-stream memory-bandwidth roofline**, and its aggregate throughput barely moves
from 1 stream to 5 (196 -> 208 tok/s). The target of 500-750 tok/s aggregate sits
*below* the worst-case batch-5 ceiling of 1,417 tok/s.

Full numbers and method: [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

## Target hardware

Linux x86_64, NVIDIA compute capability **12.0** (`sm_120a`, RTX 5090), driver for
CUDA 13 (580+), C++20 compiler, ~50 GB disk. One GPU is sufficient for the throughput
target; a second helps only by making 5 x 512K of KV resident instead of streamed.

## Building on this machine

`bash scripts/install.sh` bootstraps a **private** toolchain - uv, cmake 4.4.4,
ninja 1.13.2 and the CUDA 13.4.92 toolkit all land inside this repo under `.tools/`
and `.cuda-toolkit/`. Nothing system-wide is installed or changed. Versions are pinned
in `runtime-manifest.json`, the same way the Inkling engine does it.

This matters because the system CUDA on the target box is 12.4, which **cannot** target
`sm_120a`. The private toolkit sidesteps that without touching the system.

Verified on the development box:

```
driver 590.48.01, compute capability 12.0
cmake 4.4.4 / ninja 1.13.2
nvcc 13.4.92, host compiler /usr/bin/c++ (g++ 15)
sm_120a kernel launched and synchronised OK
```

Then build and run the hardware probe:

```bash
. .tools/env && cd native
"$CMAKE" --preset blackwell -DCMAKE_MAKE_PROGRAM="$NINJA" \
  -DCMAKE_CXX_COMPILER="$CXX_PATH" -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc"
"$CMAKE" --build --preset blackwell --target qwen4-bench
./build-blackwell/qwen4-bench
```

which reports measured bandwidth and the PLE-style gather rate - see
[docs/PERFORMANCE.md](docs/PERFORMANCE.md).

## What makes Qwen4 hard

Not a vanilla transformer. From the real `config.json`:

- **30 of 40 layers are gated delta-net linear attention** — constant state, no KV growth.
  Only **10 layers** keep a KV cache (2 KV heads, `head_dim` 256). This is why 512K is
  affordable at all: **10,560 B/token at int8**, so 5.16 GiB per sequence at 512K.
- **Hyper-connections**, 4 residual streams, low-rank gated (`hc_lowrank` 256).
- **QSA sparse indexer**, `indexer_budget` 2048 — selects what the full-attention layers read.
- **PLE n-gram table**: 160,003,086 rows, 20.3 GiB at Q8_0, on the token path.
- **MTP head** — worth ~+45% decode in measurement here.
- 256 experts, 8 active, `moe_intermediate_size` 512.

Detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Layout

```
native/           C++/CUDA engine
  src/kernels/    attn linattn moe dense indexer ple draft head prefill
  src/model/      loader, schedule, generator
  src/serve/      OpenAI-compatible server
  src/text/       chat template, tokenizer
  apps/serve/     ingine-serve
  apps/bench/     microbenchmarks
tools/bench.py    load generator: per-stream and aggregate tok/s over the OpenAI API
tools/compare.py  head-to-head against Strata, with a verdict vs the target
tools/inventory.py  load plan + tensor coverage from checkpoint metadata
docs/             ARCHITECTURE, PERFORMANCE, PLAN
```

## Comparing against Strata

`tools/compare.py` runs identical scenarios against several OpenAI-compatible endpoints
and judges each against the target:

```bash
python3 tools/compare.py \
  --engine "strata,http://127.0.0.1:8001/v1,qwen4-35b-a3b-ultra,$STRATA_API_KEY" \
  --engine "qwen4-ingine,http://127.0.0.1:8002/v1,qwen4" \
  --scenario 1x1024 --scenario 5x1024
```

An endpoint that is down prints "not running" rather than failing, so the comparison is
runnable today with only Strata up. First result: **Strata is 2.48x short of the
target** at 5 concurrent. Full table in [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

## Inspecting the checkpoint

`tools/inventory.py` builds the engine's load plan from ~7 MB of checkpoint metadata,
no weights needed, and proves every tensor is claimed by a subsystem:

```bash
python3 tools/inventory.py <snapshot-dir> --emit docs/load-plan.json
```

## Acceptance gate

```bash
python3 tools/bench.py --base-url http://127.0.0.1:8001/v1 --model qwen4 \
  --concurrency 5 --prompt-tokens 1024 --max-tokens 256
```

Done when `per_stream_tok_s_median >= 100` with `ok == 5`, and the same holds at
`--prompt-tokens 500000`.

The harness runs today against any OpenAI-compatible server, so the baseline is
reproducible before a line of CUDA is written.

## Kernel-writing reference

The HuggingFace `cuda-kernels` skill is vendored at `.claude/skills/cuda-kernels/` for
its CUDA craft (vectorised loads, warp-shuffle reductions, tiling). Its build model -
PyTorch ABI3 extensions via kernel-builder and Nix, targeting sm_90/sm_80/sm_75 - does
**not** apply to this engine, which is standalone C++/CUDA on sm_120a with no PyTorch at
runtime. See [docs/KERNEL-SKILL.md](docs/KERNEL-SKILL.md) for what is taken and what is not.

## Reuse from the Inkling engine

Serving, chat/text, core allocator and the CMake/CUDA bootstrap port over well
(~5k LOC). The kernel layer (~10.5k LOC there) is largely new: none of
hyper-connections, gated delta-net, QSA or PLE have an equivalent.

## Licence

Follows the upstream Inkling engine's licensing for any reused code; Qwen4 weights
remain under Qwen's model terms.
