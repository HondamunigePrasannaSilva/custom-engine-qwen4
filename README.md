# custom-engine-qwen4

This is a CUDA inference server for **Qwen4-35B-A3B** that runs on a single RTX 5090. It holds up to five
conversations at once, each up to 512K tokens long, and it speaks both the OpenAI and the Anthropic APIs. That last
part means you can point Claude Code at it and use it as a local coding model for a small team.

It started as a Qwen4-only extract of [Basalt](https://github.com/jesdga95/basalt) (MIT, by Jesús Gulfo, itself a
fork of [Strata](https://github.com/Niko1221/Strata)) at commit `8803663`. We copied only what a Qwen4 build needs
and then worked on the part that gets slow at long context: the sparse-attention indexer. We also added per-person
API keys so it can be shared. Everything below was measured on one card.

![Five agents at ~500K context each, in the terminal monitor](docs/img/tui_overview.png)

*Five agents decoding at once, each holding about 500K tokens of context: 178-265 tok/s each and 1,080 tok/s in
total, with the card at 99% and 477 W.*

## How it works

![Architecture of the server](docs/img/architecture.svg)

There are two processes. The Python server (`serve/`) handles HTTP. It checks the caller's key, turns Anthropic or
OpenAI requests into token ids, and gives each conversation one of five slots. It also keeps finished conversations
cached, so the next turn of a Claude Code session only reads the new part. The C++/CUDA engine (`bin/basalt`) runs
the model. The weights and the experts in use stay on the card. Each agent keeps its first 256K tokens of KV cache
in VRAM, and anything beyond that sits in pinned host RAM and is streamed in when needed. A small drafter (DFlash 2)
guesses several tokens ahead and the model checks them in one pass. Green marks the two parts we changed.

![One decode step](docs/img/decode_step.svg)

Most of the model's layers are gated DeltaNet, with a fixed-size state that does not grow with context. The other
ten layers use QSA sparse attention: they score every 4-token block of the context, keep the best 2,048 blocks and
attend over only those. So attention itself stays cheap, but the scoring has to read every agent's whole index on
every step. At 5 × 512K that scoring was the largest cost that grew with context, which is why we started there.

## Experiments

### Setup

| | |
|---|---|
| Hardware | one RTX 5090 32 GB (GPU 0 of two; the second card was not used), Threadripper 7960X, 123 GB RAM, PCIe 5.0 x16 |
| Model | Qwen4-35B-A3B, Basalt's calibrated NVFP4 pack (`fde27ca`), NVFP4 KV cache |
| Our flags | `--kv nvfp4 --max-context 524288 --max-running 5 --ple-io ram --kv-resident 262144` |
| Compared with | Basalt `8803663` with the **same pack and flags**; vLLM (`vllm/vllm-openai:qwen4`, NVFP4, fp8 KV); Strata 0.2.29 (its own pack) |
| Workload | 5 agents at once, each with its own prompt (no shared prefix), 2,048 tokens out; synthetic text |
| Metric | **tokens per agent** = all output tokens / wall time / 5. Waiting counts, so an engine that serves agents in turns is not flattered. We also report the slowest agent. |

Each engine ran one pass of the sweep. Between repeated runs of the same engine we see about 5% spread, and up to
10% at 512K. So we don't read anything into differences smaller than that. Raw files are in [results/](results/),
the scripts in [Reproduce](docs/RESULTS.md#reproduce), and the full tables in [docs/RESULTS.md](docs/RESULTS.md).

### 1. Decode speed as context grows

![Figure 1](docs/img/sweep_decode.png)

**Figure 1.** Tokens per agent (a) and for the slowest agent (b), five agents at 32K-512K context each.

| context | Strata | vLLM | Basalt, same flags | ours (C2) |
|---|---:|---:|---:|---:|
| 32K | 15 | 117 | 263 | 260 |
| 128K | 3 | 33 | 214 | 234 |
| 256K | 1 | 14 | 185 | 171 |
| 512K | not run | does not fit | 134 | **150** |

Up to 256K, ours and Basalt are within noise of each other, which is expected because they share most of the code.
The 256K point looks like a loss for us, but three repeats gave 239 / 199 / 200 for ours and 221 / 201 / 182 for
Basalt. The difference shows up at 512K, where the indexer dominates. This sweep used the C2 kernel, and with C3
(Experiment 3) ours reaches 174 there.

vLLM is competitive at 32K but has room for only 313K tokens of KV in total on one card. From 128K on it serves
agents in turns, and it cannot hold even a single 512K context. Strata starts at 15 tok/s and drops to about 1.

### 2. Cold start

![Figure 2](docs/img/sweep_cold_start.png)

**Figure 2.** Time until the last of five fresh prompts gets its first token (log scale).

Ours and Basalt share the prefill path, so they overlap: 5.4 s at 32K and 91 s for five 512K prompts. vLLM is 1.2-2x
slower where it fits, and Strata 12-31x slower. In real use this cost is paid once per conversation. Later turns
reuse the cache (see Experiment 4).

### 3. One kernel change, measured before and after (C3)

The indexer used to store its pooled keys in FP32 and read them with a reduction tree. In C3 we store them in BF16,
which halves the bytes read and saves about 1.6 GB of VRAM at 5 × 512K. Each GPU lane now owns one key block and
reads its 256-byte row once for up to four query rows. C1 and C2 were earlier rewrites of the same kernel that give
bit-identical scores.

![Figure 3](docs/img/indexer_scores_kernel.png)

**Figure 3.** Time of the indexer kernel for one layer, 5 agents × 510K (micro-benchmark, same inputs).

![Figure 4](docs/img/c3_before_after.png)

**Figure 4.** Serving speed before and after C3, same scenarios, flags and GPU. Bars are means, dots single runs.

At 512K the kernel went from 272 to 135 µs per layer, and serving from 145 to 174 tok/s per agent (+21%). At
shorter contexts the indexer is a smaller share of the step, so the gain shrinks: +6% at 32K, and +2% at 256K,
which is within noise.

Lower precision could cost quality, so we checked. We ran the same fixed text through both builds at 32K-508K and
compared the next-token loss on 2,047 scored tokens per context:

![Figure 5](docs/img/c3_quality.png)

**Figure 5.** Change in next-token loss, BF16 keys minus FP32 keys, with 95% intervals. Below zero means BF16 did
better.

At four of five lengths the interval includes zero. At 256K BF16 came out slightly *better* (−0.011 nats), which we
read as noise in which blocks get picked rather than a real gain. The top-1 token matched 96.6-98.7% of the time. A
handful of mismatches is normal when blocks near the top-k cutoff trade places. We found no sign of a quality loss.

### 4. Claude Code end to end

Throughput numbers don't show whether real agents work, so we ran the real thing. `tools/cc_test/cc_test.sh` starts
N `claude -p` sessions at once against the server, each in its own copy of a project, and checks the result
afterwards.

| task | at once | result | time per session |
|---|---:|---|---|
| fix 3 bugs in a small package until its tests pass | 5 | 5/5 pass, tests untouched | 8-11 s |
| same, over the tailnet | 5 | 5/5 | 9-11 s |
| read 29 source files (~200K context each), count each file's functions | 5 | 5/5 exact; one wrote its answer to the wrong folder | 65-91 s |
| bug fix, five users with their own keys | 5 | 5/5 | 8-12 s |
| read and count (30 files), five users | 5 | 5/5 exact | 61-73 s |

Prefix reuse was 79-99% per request, so after the first turn a session only reads what is new. While all five were
working, long replies ran at 147-364 tok/s per agent. This tests the API that the interactive app also uses, not
the interactive screen itself. Transcripts are in `results/claude-code/`.

### Limitations

- One run per point in the sweep. Differences under ~5% (10% at 512K) are not established.
- The prompts are synthetic. Draft acceptance on real agent traffic may differ (we saw 59-69%).
- Strata runs different weights, so it is a system comparison, not a kernel comparison. vLLM ran its own NVFP4
  checkpoint.
- The quality check covers C3 only. C1 and C2 are bit-identical by construction, which a pinned hash test checks.

## Why start from Basalt

Basalt already ran this model on this card: NVFP4 experts, long-context KV, continuous batching, speculative
decoding and both APIs. Starting there gave us a working server on day one, so the time could go into the
long-context path instead of rebuilding the basics.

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

## Sharing it with a team (Claude Code over Tailscale)

The server speaks the Anthropic Messages API, so Claude Code can use it as its model. On a Tailscale network the
whole office can share the card. Everyone gets their own key, which you can limit or revoke without restarting:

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
- The model is Qwen4-35B-A3B. Claude Code's tools all work, but the coding is at that model's level.

How this was tested is in [Experiment 4](#4-claude-code-end-to-end).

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
.venv/bin/python -m pytest serve/tests -n auto                       # server: 1824 passed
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
- `tools/plot_results.py` - the README's figures from `results/` (`uv run --with matplotlib python tools/plot_results.py`).
- `tools/diagrams.py` - the two architecture diagrams, as SVG.
- `tools/keys.py` - team API keys: add, revoke, rotate, limit, usage.
- `tools/cc_test/cc_test.sh` - runs N Claude Code sessions against the server at once and checks their work.

## Licence

MIT: Basalt's [LICENSE](LICENSE) is kept unchanged, with the licences of the code Basalt
adapts (Strata, Infernix, ggml/llama.cpp, NInfer) in
[THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES). Qwen4 weights remain under Qwen's terms.
