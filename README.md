# custom-engine-qwen4

A CUDA inference engine for **Qwen4-35B-A3B** that serves several long-context agents at once from a single
RTX 5090: each agent keeps its own conversation of up to 512K tokens, and the server speaks both the OpenAI and the
Anthropic (`/v1/messages`) APIs, so coding agents such as Claude Code can use it directly.

It is a **Qwen4-only extract of [Basalt](https://github.com/jesdga95/basalt)** (MIT, by Jesús Gulfo, itself a fork
of [Strata](https://github.com/Niko1221/Strata)), taken at upstream commit `8803663` (2026-12-12), plus our own
kernel work on long-context decoding. Only the code a Qwen4 build compiles, the server and converter code it
imports, and the data files it reads were copied; see [What was extracted](#what-was-extracted).

- **Model:** Qwen4-35B-A3B (mixture of experts, 3B active), NVFP4 weights, NVFP4 KV cache.
- **Long context:** QSA sparse attention picks the 2,048 most relevant 4-token blocks per step, so decode cost grows
  slowly with context; KV beyond a chosen number of cells per agent lives in pinned RAM.
- **Many agents:** continuous batching of up to 5 sequences, speculative decoding (MTP drafts), conversation cache.
- **One card:** everything measured here runs on GPU 0 alone.

![Five agents decoding at ~500K context each, live in the terminal monitor](docs/img/tui_overview.png)

*The terminal monitor (`monitor/monitor.py`) while 5 agents decode at once, each holding ~500K tokens of context:
178-265 tok/s per agent, 1,080 tok/s together, the RTX 5090 at 99% and 477 W.*

## Results

One RTX 5090 (GPU 0 only), the same client and prompts for every engine: 5 agents at once, each with its own
context of 32K to 512K tokens, 2,048 tokens out. Compared: Basalt 8803663 run with the same flags as ours, vLLM
(its qwen4 image, NVFP4) and Strata 0.2.29. **Ours in dark green.**

![Tokens per agent vs context](docs/img/sweep_decode.png)

![Slowest agent vs context](docs/img/sweep_decode_slowest.png)

- **512K (the full window):** ours 150 tok/s per agent, Basalt 134 in this sweep; with the latest kernel change
  (C3, below) ours is at 174.
- **32K-256K:** ours and Basalt are close. The one sweep run at 256K had ours lower (171 vs 185); three repeats
  gave ours 239 / 199 / 200 and Basalt 221 / 201 / 182, so that gap is run-to-run noise.
- **vLLM** keeps up to 64K (117 tok/s at 32K) but has room for only 313K tokens of history in total on one card:
  from 128K it serves agents in turns, and the waiting counts. It cannot hold one 512K context.
- **Strata** runs 15 tok/s per agent at 32K and falls from there (about 1 tok/s at 468K).

![Cold start vs context](docs/img/sweep_cold_start.png)

Reading five fresh prompts: ours and Basalt share the prefill path (91 s for five 510K prompts); vLLM 1.2-2x
slower where it fits; Strata 13-31x slower.

![Decode speed per agent at 1K, 468K and 510K](docs/img/decode_per_agent.png)

### Engine changes

The largest context-dependent cost of a decode step at 512K is the sparse-attention indexer scoring every 4-token
block of every agent's context. Our changes so far rewrite that kernel:

![QSA indexer block scores kernel](docs/img/indexer_scores_kernel.png)

- **C1, C2:** many dot products reduced in one transposed butterfly; output bit for bit Basalt's (a pinned hash
  test checks it).
- **C3:** the indexer's keys stored in BF16 instead of FP32 (half the bytes read, ~1.6 GB less VRAM at 5 x 512K),
  and one GPU lane per key block. Scores are checked against a double-precision reference.

Every change is measured before and after with the same scenarios, flags and GPU. C3:

![C3 before vs after](docs/img/c3_before_after.png)

- **512K: 145 -> 174 tok/s per agent (+20%)**; 32K +7%, 128K +4%, 256K within noise. Kernel: 272 -> 135 us a layer.
- **Quality:** the same fixed text (32K-508K contexts, 2,047 scored tokens each) through both builds. Next-token loss
  is unchanged within noise at every length; the top token is the same 96.6-98.7% of the time.

![C3 quality](docs/img/c3_quality.png)

Numbers, setup, caveats and how to reproduce: **[docs/RESULTS.md](docs/RESULTS.md)**; raw data in
[results/](results/); the plots are generated from it by `tools/plot_results.py`. Plan: [docs/PLAN.md](docs/PLAN.md).

## Why Basalt as the starting point

Basalt already runs Qwen4-35B-A3B on an RTX 5090: NVFP4 experts, int8/NVFP4 KV to 1M
context, continuous batching (`--max-running`), MTP and DFlash 2 drafting, two-GPU modes,
and an OpenAI + Anthropic (`/v1/messages`) server. Starting from it instead of writing kernels from scratch gave
a working long-context server on day one; the work here is making it faster for this one workload.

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

## Use it from Claude Code (this PC or a whole tailnet)

The server speaks the Anthropic API (`/v1/messages`), so Claude Code can use it as its model. For a team on the
same Tailscale network, each person gets their own API key, like an Anthropic console for the office:

```bash
# once, as admin: your own admin key, then one key per person (printed once; only a hash is kept)
head -c 24 /dev/urandom | base64 > ~/.config/qwen4-admin.key && chmod 600 ~/.config/qwen4-admin.key
.venv/bin/python tools/keys.py ~/.config/qwen4-users.json add alice      # alice: qk-...
.venv/bin/python tools/keys.py ~/.config/qwen4-users.json add bob --max-running 3

CUDA_VISIBLE_DEVICES=0 bin/basalt serve ../models/Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt \
  --python .venv/bin/python --host "$(tailscale ip -4)" --port 8002 \
  --api-key-file ~/.config/qwen4-admin.key --users-file ~/.config/qwen4-users.json \
  --kv nvfp4 --max-context 524288 --max-running 5 --ple-io ram --kv-resident 262144
```

Each person, on their own PC (`<server>` is the machine's tailnet name, `<their key>` the `qk-...` key):

```bash
ANTHROPIC_BASE_URL=http://<server>:8002 ANTHROPIC_AUTH_TOKEN=<their key> \
ANTHROPIC_MODEL=qwen4 ANTHROPIC_SMALL_FAST_MODEL=qwen4 \
CLAUDE_CODE_MAX_CONTEXT_TOKENS=524288 claude
```

Managing the team, while the server runs (it re-reads the users file; no restart):

| command (`tools/keys.py USERS_FILE ...`) | effect |
|---|---|
| `add NAME [--max-running N]` | a new user; prints their key once (default: 2 requests at once) |
| `revoke NAME` / `enable NAME` | the key stops / starts working at once; the others are untouched |
| `rotate NAME` | a new key for NAME, the old one stops working |
| `limit NAME N` | at most N requests at once for NAME (0 = no limit); past it the server waits 2 s, then answers 429, which Claude Code retries |
| `list` / `usage [--days D]` | the users; requests, tokens (and how many were actually read rather than cached) and busy time per user |

![The monitor with a team: each agent row names its user](docs/img/tui_team.png)

- A user key reaches the model APIs only (messages, chat/completions, responses, token counts, the model list);
  the controls (`/load`, `/unload`, `/v1/vram`, pricing, sleep) and the statistics (`/metrics`, `/slots`,
  `/v1/status`) need the admin key: 403 otherwise. The monitor takes the admin key from `ENGINE_API_KEY`.
- Five sessions run at once, each with its own up-to-512K conversation; a sixth waits for a free slot. Later turns
  reuse the cached conversation (95-99% of each Claude Code request in our runs), so they start fast.
- Bound to the tailnet address, the server is not reachable from the LAN or from `127.0.0.1`. Traffic is plain HTTP;
  Tailscale encrypts it between machines. Do not expose the port beyond the tailnet.
- One shared key still works: `--api-key-file` alone, without `--users-file`.
- The model is Qwen4-35B-A3B: Claude Code's tools work, the coding is at that model's level.

**Tested** (`tools/cc_test/cc_test.sh`, real `claude -p` sessions, GPU 0, 2026-12-13):

| test | sessions at once | result | time per session |
|---|---|---|---|
| fix 3 bugs in a small package until its tests pass | 5 | 5/5 all tests pass, tests untouched | 8-11 s |
| same, through the tailnet name | 5 | 5/5 | 9-11 s |
| read 29 source files in full (~150K tokens, ~200K context each, ~1M on the card), count each file's functions | 5 | 5/5 counts exact; 1 wrote its answer to the wrong folder | 65-91 s |
| fix, 5 team users with their own keys (limit 2 each) | 5 | 5/5 | 7.9-11.9 s |
| read and count (30 files), 5 team users | 5 | 5/5 counts exact | 61-73 s |

Details and transcripts: [docs/RESULTS.md](docs/RESULTS.md#claude-code-end-to-end), `results/claude-code/`.
The non-interactive `claude -p` uses the same API as the interactive app; the interactive screen itself was not
part of the test.

## Statistics in the terminal

`monitor/` is Strata's terminal monitor (MIT, [monitor/LICENSE.strata](monitor/LICENSE.strata)), the ten files
it runs on copied in, so it needs neither Strata nor its server package:

```bash
uv pip install --python .venv/bin/python -r requirements-monitor.txt     # textual
.venv/bin/python monitor/monitor.py                      # live views of http://127.0.0.1:8002
.venv/bin/python monitor/monitor.py --once [--json]      # one snapshot
```

Views: overview (the image at the top: card tiles with a minute of history, and an **Agents** panel with each
agent's state, context, speed bar, speed sparkline and tokens out), serving, requests, engine, hardware, logs. Against this server it reads `/health`, `/v1/status`, `/metrics` and
`/slots`; fields only Strata's newer `/v1/telemetry` reports (groups, batch rows, admission) show `--`.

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
- `tools/compare.py` - head-to-head against other endpoints.
- `tools/inventory.py` - load plan and tensor coverage from checkpoint metadata.
- `monitor/monitor.py` - Strata's terminal monitor, adapted to this server (per-agent rows from `/slots`).
- `scripts/suite_vllm.sh` - the same suite against vLLM (Docker, `vllm/vllm-openai:qwen4`) on GPU 0.
- `tools/plot_results.py` - the README's plots from `results/` (`uv run --with matplotlib python tools/plot_results.py`).

## Licence

MIT: Basalt's [LICENSE](LICENSE) is kept unchanged, with the licences of the code Basalt
adapts (Strata, Infernix, ggml/llama.cpp, NInfer) in
[THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES). Qwen4 weights remain under Qwen's terms.
