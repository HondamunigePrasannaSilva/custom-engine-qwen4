# custom-engine-qwen4

A CUDA inference engine for **Qwen4-35B-A3B**, targeting **5 concurrent agents at 512K
context, 100-150 tok/s each**, served to Claude Code over the Anthropic API.

It is a **Qwen4-only extract of [Basalt](https://github.com/jesdga95/basalt)** (MIT, by
Jesús Gulfo, itself a fork of [Strata](https://github.com/Niko1221/Strata)), taken at
upstream commit `8803663` (2026-12-12). Only the code a Qwen4 build compiles, the server and
converter code it imports, and the data files it reads were copied; the other nine models
Basalt supports were removed. See [What was extracted](#what-was-extracted).

## Results

One RTX 5090 (GPU 0 only), the same client and prompts for every engine: 5 agents at once, each with its own
context of 32K to 512K tokens, 2048 tokens out. **Ours in dark green**; the target is 100 tok/s for every agent.

![Tokens per agent vs context](docs/img/sweep_decode.png)

![Slowest agent vs context](docs/img/sweep_decode_slowest.png)

- **At the full 512K window ours is the fastest:** 150 tok/s per agent (slowest 176 counted from its first token),
  Basalt with the same flags 134, Basalt as shipped 96 - below the target. vLLM cannot hold one 512K context on
  one card; Strata was too slow to run there (about 1 tok/s at 468K).
- **32K-128K:** ours and both Basalts within run-to-run noise of each other (~260 tok/s at 32K).
- **256K: ours is behind both Basalts (171 vs 185 and 193).** Our `--kv-resident 262144` keeps each agent's first
  256K cells on the card and the rest in RAM; at 256K + output an agent just crosses that line and pays for the
  RAM path that Basalt without it does not use. Next fix: choose the resident size from the free memory.
- **vLLM** (its qwen4 image, NVFP4) keeps up to 64K (117 tok/s at 32K) but has room for only 313K tokens of
  history in total on one card: from 128K it serves agents in turns, and the waiting counts.
- **Strata** runs 15 tok/s per agent at 32K and falls from there.

![Cold start vs context](docs/img/sweep_cold_start.png)

Reading five fresh prompts: ours and Basalt are the same code path (91 s for five 510K prompts); vLLM 1.2-2x
slower where it fits; Strata 13-31x slower.

### Latest change, C3: indexer keys in BF16 (before and after)

The sweep plots above are from before C3. C3 stores the sparse-attention indexer's pooled keys in BF16 instead of
FP32 (half the bytes its block scores read at long context, ~1.6 GB less VRAM at 5 x 512K) and gives each key block
its own GPU lane. Same scenarios, same flags, GPU 0, alternating before / after runs:

![C3 before vs after](docs/img/c3_before_after.png)

- **512K: 145 -> 174 tok/s per agent (+20%)**, slowest agent 147-184 -> 189-200; 32K +7%, 128K +4%, 256K within
  run-to-run noise. The kernel alone: 272 -> 135 us a layer at 5 x 510K.
- **Quality:** the same fixed text (32K-508K contexts, 2,047 scored tokens each) through both builds. Next-token loss
  is unchanged within noise at every length; the top token is the same 96.6-98.7% of the time (KLD 0.004-0.010).

![C3 quality](docs/img/c3_quality.png)

### At 1K and 468K

![Decode speed per agent, 5 agents at once](docs/img/decode_per_agent.png)

![QSA indexer block scores kernel](docs/img/indexer_scores_kernel.png)

Our kernel changes so far: the sparse-attention indexer's block scores, the largest context-dependent cost of a
decode step at 512K. C1 and C2 reduce many dot products in one transposed butterfly, bit for bit Basalt's output (a
pinned hash test checks it); C3 stores the keys in BF16 and checks the scores against a double-precision reference.

Numbers, setup, caveats and how to reproduce: **[docs/RESULTS.md](docs/RESULTS.md)**; raw data in
[results/](results/); the plots are generated from it by `tools/plot_results.py`. Plan: [docs/PLAN.md](docs/PLAN.md).

## Why Basalt as the starting point

Basalt already runs Qwen4-35B-A3B on an RTX 5090: NVFP4 experts, int8/NVFP4 KV to 1M
context, continuous batching (`--max-running`), MTP and DFlash 2 drafting, two-GPU modes,
and an OpenAI + Anthropic (`/v1/messages`) server. Starting from it instead of writing kernels from scratch got
the target met on day one; the work here is making it faster for this one workload.

## Requirements

Linux x86-64 (AVX2), NVIDIA compute capability 12.0 (RTX 5090), driver for CUDA 13 (580+),
C++20 compiler (GCC 13+), Python 3.12, ~50 GB disk for the checkpoint plus the pack.

## Build

`bash scripts/install.sh` bootstraps a **private** toolchain inside the repo - uv,
cmake 4.4.4, ninja 1.13.2, CUDA 13.4.92 under `.tools/` and `.cuda-toolkit/` - pinned in
`runtime-manifest.json`. Nothing system-wide is touched (the system CUDA here is 12.4,
which cannot target sm_120).

```bash
. .tools/env
"$CMAKE" -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_MAKE_PROGRAM="$NINJA" -DCMAKE_CXX_COMPILER="$CXX_PATH" \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc"
"$CMAKE" --build build          # bin/basalt, bin/basalt-bench, bin/basalt-vision, bin/basalt-device
```

Qwen4 is the only model, so `-DBASALT_MODELS` is not needed. Add `-DBUILD_TESTING=ON` for
the C++ tests.

The server and converter are Python:

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
```

## Weights

The engine runs a `.basalt` pack. The one measured here is Basalt's published, calibrated NVFP4 pack (32.0 GiB,
Apache-2.0), built from Qwen's BF16 checkpoint:

```bash
HF_HUB_DISABLE_XET=1 .tools/venv/bin/python -c "from huggingface_hub import snapshot_download as d; \
  d('jesdga/Qwen4-35B-A3B-Basalt', revision='fde27ca96fb02865c677d689a453ae23e826ddfb', \
    allow_patterns=['Qwen4-35B-A3B-NVFP4.basalt','README.md','LICENSE'], local_dir='../models/Qwen4-35B-A3B-Basalt')"
```

To build a pack yourself: `scripts/download.sh` fetches `Qwen/Qwen4-35B-A3B-FP8` (60 GB) and
`tools/convert/convert.py --checkpoint` converts it ([recipe](docs/model-file/qwen4-35b-a3b.md)). From the FP8
checkpoint the experts are rounded twice, and calibration needs vLLM with the whole model on one GPU, so the
published pack is the better one on this hardware.

## Run

The measured one-card configuration (5 agents x 512K on one RTX 5090):

```bash
CUDA_VISIBLE_DEVICES=0 bin/basalt serve ../models/Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt \
  --python .venv/bin/python --port 8002 \
  --kv nvfp4 --max-context 524288 --max-running 5 --ple-io ram --kv-resident 262144
```

Model on the card (19 GiB), the n-gram table in RAM (10.7 GiB), each agent's KV past 262,144 cells in pinned RAM.
Configuration reference: [docs/configuration/](docs/configuration/index.md), [docs/running.md](docs/running.md).

**Claude Code** speaks the Anthropic API, which the server provides at `/v1/messages`:

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8002 ANTHROPIC_AUTH_TOKEN=local \
ANTHROPIC_MODEL=qwen4 ANTHROPIC_SMALL_FAST_MODEL=qwen4 \
CLAUDE_CODE_MAX_CONTEXT_TOKENS=524288 claude
```

(Not yet verified against this tree - it is a gate in [docs/PLAN.md](docs/PLAN.md).)

## Statistics in the terminal

`monitor/` is Strata's terminal monitor (MIT, [monitor/LICENSE.strata](monitor/LICENSE.strata)), the ten files
it runs on copied in, so it needs neither Strata nor its server package:

```bash
uv pip install --python .venv/bin/python -r requirements-monitor.txt     # textual
.venv/bin/python monitor/monitor.py                      # live views of http://127.0.0.1:8002
.venv/bin/python monitor/monitor.py --once [--json]      # one snapshot
```

Views: overview, serving, requests, engine, hardware, logs. Against this server it reads `/health`, `/v1/status`
and `/metrics`; fields only Strata's newer `/v1/telemetry` reports (slot occupancy, batch rows) show `--`
until the server serves that route ([docs/PLAN.md](docs/PLAN.md) Phase 4).

## Tests

```bash
.venv/bin/python -m pytest serve/tests -n auto                       # server: 1815 passed
(cd tools/convert && ../../.venv/bin/python -m unittest discover -p "test_*.py")   # converter: 282 OK
(cd tools/migrations && ../../.venv/bin/python -m unittest discover -p "test_*.py")
ctest --test-dir build -L cpu -j 24 && ctest --test-dir build -L gpu -j 1      # cpu 137/138, gpu 171/174
```

The three C++ failures fail identically on untouched upstream Basalt on this machine:
`pdl_order` needs `cuobjdump`, which the private toolkit does not install; `hc8_parity` and
`prefill_hc_up_mix_test` (hyper-connection kernels: a tolerance miss, and a fused kernel not
bitwise equal to the two-step path) look like toolchain numerics with CUDA 13.4.92 - open
in [docs/PLAN.md](docs/PLAN.md) Phase 1c. `generate_prompt_test` skips: it needs a
Flash-Next pack.

`requirements-test.txt` adds pytest to the server's requirements.

## What was extracted

| | how it was chosen |
|---|---|
| C++/CUDA (1,112 files) | what a `-DBASALT_MODELS=qwen4exp` build of upstream compiles and includes, from the compiler's own dependency records, tests included |
| `CMakeLists.txt` | upstream's, with every `if(BASALT_MODEL_<X>)` decided for Qwen4 only: taken branches kept, dead ones removed |
| Python (server, converter) | the import closure of `serve.server`, `tools/convert/convert.py` and the kept tests; per-model dispatch reduced to Qwen |
| `data/` | the Qwen4 expert profile (the server refuses to start without it), MTP draft vocabulary, bench prompts |
| `docs/` (Basalt's) | the operating docs - running, configuration, architecture, the Qwen4 model/precision/pack pages - which the server's built-in docs search also serves |

Removed: DeepSeek-V4.1, Qwen3.5/3.6/3.8, Hy4-flash, Inkling 2, ERNIE-5.5, Gemma 4,
GLM-5.3 - their sources, converters, dialects, tests, packs' docs and data.

Kept on purpose although they name other models: shared code that Qwen4 compiles or calls
(`checkpoint_qwen35.py`'s FP4 rounding, `dfly_attach.py`'s header reader, the multi-model
tokenizer tables, the vision encoder's Hy4 branch). Lost test coverage: the cross-model
tests `adapter_registry_test`, `batch_rows_test`, `gguf_split_test`, and one router test
that needs two different models.

## Our own tools

- `scripts/suite_engine.sh` - start an engine on GPU 0, run the benchmark suite S1-S5, keep results, stop it.
- `scripts/bench_suite.sh` - the suite against any running server; results go to `results/suite/`.
- `tools/bench.py` - load generator: distinct prompts per agent (`--corpus` for source code), per-agent and
  aggregate tok/s, token counts from the server's usage report.
- `tools/compare.py` - head-to-head against other endpoints, with a verdict against the target.
- `tools/inventory.py` - load plan and tensor coverage from checkpoint metadata.
- `monitor/monitor.py` - Strata's terminal monitor for this server.
- `scripts/suite_vllm.sh` - the same suite against vLLM (Docker, `vllm/vllm-openai:qwen4`) on GPU 0.
- `tools/plot_results.py` - the README's plots from `results/` (`uv run --with matplotlib python tools/plot_results.py`).

## Licence

MIT: Basalt's [LICENSE](LICENSE) is kept unchanged, with the licences of the code Basalt
adapts (Strata, Infernix, ggml/llama.cpp, NInfer) in
[THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES). Qwen4 weights remain under Qwen's terms.
