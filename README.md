# custom-engine-qwen4

A CUDA inference engine for **Qwen4-35B-A3B**, targeting **5 concurrent agents at 512K
context, 100-150 tok/s each**, served to Claude Code over the Anthropic API.

It is a **Qwen4-only extract of [Basalt](https://github.com/jesdga95/basalt)** (MIT, by
Jesús Gulfo, itself a fork of [Strata](https://github.com/Niko1221/Strata)), taken at
upstream commit `8803663` (2026-12-12). Only the code a Qwen4 build compiles, the server and
converter code it imports, and the data files it reads were copied; the other nine models
Basalt supports were removed. See [What was extracted](#what-was-extracted).

> **Status:** the extract builds and its test suites pass (see [Tests](#tests)). No Qwen4
> pack has been converted or served from this tree yet; that, and measuring against the
> target, is the next phase. Plan: [docs/PLAN.md](docs/PLAN.md).

## Why Basalt as the starting point

Basalt already runs Qwen4-35B-A3B on an RTX 5090: NVFP4 experts, int8/NVFP4 KV to 1M
context, continuous batching (`--max-running`), MTP and DFlash 2 drafting, two-GPU modes,
and an OpenAI + Anthropic (`/v1/messages`) server. Its own published 5090 figures are
2,151 tok/s aggregate at 4 concurrent and 383 tok/s single-stream at 500K
([docs/models/qwen4-35b-a3b.md](docs/models/qwen4-35b-a3b.md)); **none of these have been
measured on this box yet**, and no 5 x 512K concurrent figure is published.
The Strata baseline measured here is in [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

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

`bash scripts/download.sh` fetches `Qwen/Qwen4-35B-A3B-FP8` (60 GB, resumable) to
`../models/Qwen4-35B-A3B-FP8`. The engine runs a `.basalt` pack converted from it with
`tools/convert/convert.py --checkpoint`; the full recipe is
[docs/model-file/qwen4-35b-a3b.md](docs/model-file/qwen4-35b-a3b.md). Note: Basalt's
published pack is built from the BF16 checkpoint; from the FP8 one the experts are
dequantised and rounded to NVFP4 once more. GPU rounding (`--expert-device cuda`) needs
PyTorch, and calibration statistics (`qwen4_expert_stats.py`) need vLLM - neither is in
`requirements.txt`.

## Run

```bash
bin/basalt serve PACK.basalt --port 8002 --kv int8 --max-context 524288 --max-running 5
```

Configuration reference: [docs/configuration/](docs/configuration/index.md),
[docs/running.md](docs/running.md).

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

- `tools/bench.py` - load generator: per-stream and aggregate tok/s over the OpenAI API.
- `tools/compare.py` - head-to-head against Strata, with a verdict against the target.
- `tools/inventory.py` - load plan and tensor coverage from checkpoint metadata.

## Licence

MIT: Basalt's [LICENSE](LICENSE) is kept unchanged, with the licences of the code Basalt
adapts (Strata, Infernix, ggml/llama.cpp, NInfer) in
[THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES). Qwen4 weights remain under Qwen's terms.
