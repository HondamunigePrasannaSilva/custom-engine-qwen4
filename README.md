# custom-engine-qwen4

A CUDA inference server for **Qwen4-35B-A3B** on a single RTX 5090: five conversations at once, each up to 512K
tokens, behind an OpenAI- and Anthropic-compatible API. Point Claude Code at it and a small team has a local coding
model.

It is a Qwen4-only extract of [Basalt](https://github.com/jesdga95/basalt) (MIT, a fork of
[Strata](https://github.com/Niko1221/Strata)) at `8803663`. On top of it we rewrote the kernel that gets slow at
long context and added per-person API keys. Everything here was measured on one card.

![Five agents at ~500K context each, in the terminal monitor](docs/img/tui_overview.png)

*Five agents at ~500K context each: 178-265 tok/s per agent, 1,080 tok/s in total.*

## How it works

![Architecture of the server](docs/img/architecture.svg)

The Python server (`serve/`) checks keys, turns API requests into tokens and gives each conversation one of five
slots. It keeps finished conversations cached, so the next turn only reads what is new. The CUDA engine
(`bin/basalt`) runs the model, with a small drafter guessing tokens ahead that the model then checks in one pass.

![One decode step](docs/img/decode_step.svg)

30 of the 40 layers are gated DeltaNet, whose state does not grow with context. The other 10 use QSA sparse
attention: score every 4-token block, keep the best 2,048, attend over those. Attention stays cheap, but scoring
reads every agent's whole index each step. At 5 × 512K that was the largest cost that grows with context, so that
is where our changes went.

## Fitting it on one 32 GB card

The model is 35B parameters and five 512K contexts are 2.6M tokens of history. Out of the box this does not fit
on a 5090. vLLM, for example, has room for only 313K tokens of KV in total. These are the choices that make it fit:

| decision | what it saves | cost |
|---|---|---|
| **4-bit weights** (Basalt's calibrated NVFP4 pack) | all 10,240 experts (40 layers × 256) in ~17 GiB | a small, calibrated rounding loss |
| **Hybrid model** (the model's own design) | only 10 of 40 layers keep a KV cache at all | none: it is how Qwen4 is built |
| **4-bit KV cache** (`--kv nvfp4`) | 5 × 512K is ~18 GB instead of ~31 GB at int8 | |
| **Half of each context in RAM** (`--kv-resident 262144`) | each agent's first 256K tokens stay on the card (9.0 GiB for five); the rest lives in pinned RAM, and only the blocks the indexer picks are streamed in | prompt reading slightly slower below 512K (5.4 vs 4.8 s at 32K) |
| **n-gram table in RAM** (`--ple-io ram`) | 10.7 GiB off the card; each token reads only a few rows of it | |
| **BF16 indexer keys** (Half-width keys, below) | ~1.6 GB at 5 × 512K | none measurable |
| **Five slots, no more** (`--max-running 5`) | bounds the KV and per-slot buffers; a sixth request waits | |

The result after loading: 19.0 GiB of weights on the card, with 10,202 of the 10,240 experts resident and 38
(0.6 GiB) in RAM. There is also 9.0 GiB of KV on the card and 10.7 GiB of n-gram table in RAM. Keeping half the
KV off the card is the step that matters most. Without it the KV pushes experts out of VRAM, only 74-80% of expert
lookups hit the card, and the rest cross PCIe every token. With it, every lookup hits the card and 512K decoding is
55% faster.

## Experiments

**Setup.** One RTX 5090 (GPU 0), Threadripper 7960X, 123 GB RAM. Five agents at once, each with its own synthetic
prompt, 2,048 tokens out. We compare against Basalt with the same pack and flags, vLLM (`vllm/vllm-openai:qwen4`,
NVFP4) and Strata 0.2.29. **Tokens per agent** means all output tokens / wall time / 5, so waiting counts. Repeat
runs vary by about 5%, and up to 10% at 512K. Every benchmark, plot and diagram script is in [bench/](bench/); full
tables and how to reproduce them are in [docs/RESULTS.md](docs/RESULTS.md).

### 1. Decode speed vs context

![Figure 1](docs/img/sweep_decode.png)

| context | Strata | vLLM | Basalt, same flags | ours (Twin trees) |
|---|---:|---:|---:|---:|
| 32K | 15 | 117 | 263 | 260 |
| 128K | 3 | 33 | 214 | 234 |
| 256K | 1 | 14 | 185 | 171 |
| 512K | not run | does not fit | 134 | **150** |

Up to 256K, ours and Basalt are within noise; repeats at 256K gave 239/199/200 vs 221/201/182. At 512K, where the
indexer dominates, ours is ahead, and with Half-width keys it reaches 174. vLLM serves agents in turns from 128K on.

### 2. Cold start

![Figure 2](docs/img/sweep_cold_start.png)

Ours and Basalt share the prefill code: 91 s to read five 512K prompts. vLLM is 1.2-2x slower and Strata 12-31x.
This is paid once per conversation, because later turns hit the cache.

### 3. The indexer kernel: Butterfly, Twin trees, Half-width keys

| change | idea | scores |
|---|---|---|
| **Butterfly** | eight rows' 32 dot products reduced in one transposed butterfly: 31 shuffles instead of 160 | bit-identical |
| **Twin trees** | two 8-row butterflies interleaved, so their shuffles overlap | bit-identical |
| **Half-width keys** | keys stored in BF16 instead of FP32 (half the bytes); one lane per key block reads its row once for up to four query rows | measured below |

![Figure 3](docs/img/indexer_scores_kernel.png)

![Figure 4](docs/img/c3_before_after.png)

Half-width keys brings the kernel from 272 to 135 µs per layer, and 512K serving from 145 to 174 tok/s per agent (+21%). At
shorter contexts the indexer is a smaller part of the step, so the gain is smaller.

![Figure 5](docs/img/c3_quality.png)

To check quality, we ran the same text through both builds and compared next-token loss (2,047 tokens per
context). At four of five lengths the 95% interval includes zero. At 256K BF16 was slightly better, which we read
as noise. The top token matched 96.6-98.7% of the time. We found no sign of a quality loss.

### 4. Claude Code end to end

`bench/cc_test/cc_test.sh` runs N real `claude -p` sessions at once and checks their work afterwards.

| task (5 sessions at once) | result | per session |
|---|---|---|
| fix 3 bugs until the tests pass | 5/5 | 8-11 s |
| read 29-30 source files (~200K context each), count their functions | 5/5 exact | 61-91 s |
| both again, each session with its own user key | 5/5 | same |

79-99% of each request came from the cache. Long replies ran at 147-364 tok/s per agent with all five working.

**Limitations.** One run per sweep point, and synthetic prompts. Strata runs different weights. The quality check
covers Half-width keys only, since Butterfly and Twin trees are bit-identical, which a pinned hash test checks.

## Build and run

Needs Linux x86-64, an RTX 5090 (sm_120), a CUDA 13 driver (580+), GCC 13+, Python 3.12 and ~50 GB of disk.
`scripts/install.sh` puts a private toolchain (CUDA 13.4, cmake, ninja) inside the repo and touches nothing
system-wide.

```bash
bash scripts/install.sh && . .tools/env
"$CMAKE" -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_MAKE_PROGRAM="$NINJA" \
  -DCMAKE_CXX_COMPILER="$CXX_PATH" -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc"
"$CMAKE" --build build
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt

# weights: Basalt's calibrated NVFP4 pack (32 GiB, Apache-2.0)
HF_HUB_DISABLE_XET=1 .tools/venv/bin/python -c "from huggingface_hub import snapshot_download as d; \
  d('jesdga/Qwen4-35B-A3B-Basalt', revision='fde27ca96fb02865c677d689a453ae23e826ddfb', \
    allow_patterns=['Qwen4-35B-A3B-NVFP4.basalt','README.md','LICENSE'], local_dir='../models/Qwen4-35B-A3B-Basalt')"

CUDA_VISIBLE_DEVICES=0 bin/basalt serve ../models/Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt \
  --python .venv/bin/python --port 8002 \
  --kv nvfp4 --max-context 524288 --max-running 5 --ple-io ram --kv-resident 262144
```

To build your own pack, see [the recipe](docs/model-file/qwen4-35b-a3b.md). For every flag, see
[docs/configuration/](docs/configuration/index.md).

## Sharing it with a team

On a Tailscale network, give everyone their own key. Keys are stored as hashes, and you can change them while the
server runs:

```bash
.venv/bin/python tools/keys.py ~/.config/qwen4-users.json add alice        # prints alice's key once
# serve as above, plus:
#   --host "$(tailscale ip -4)" --api-key-file ADMIN_KEY_FILE --users-file ~/.config/qwen4-users.json
```

Each person then runs:

```bash
ANTHROPIC_BASE_URL=http://<server>:8002 ANTHROPIC_AUTH_TOKEN=<their key> ANTHROPIC_MODEL=qwen4 \
ANTHROPIC_SMALL_FAST_MODEL=qwen4 CLAUDE_CODE_MAX_CONTEXT_TOKENS=524288 claude
```

`tools/keys.py FILE` has these subcommands: `add NAME [--max-running N]`, `revoke`, `enable`, `rotate`,
`limit NAME N`, `list` and `usage`. A user key reaches only the model APIs. Loading, unloading and the statistics
need the admin key. Past a user's limit the server answers 429, and Claude Code retries. Traffic is plain HTTP, so
keep the port inside the tailnet.

## Monitor and tests

```bash
uv pip install --python .venv/bin/python -r requirements-monitor.txt
ENGINE_API_KEY=... .venv/bin/python monitor/monitor.py         # live views; --once for a snapshot

.venv/bin/python -m pytest serve/tests -n auto                       # server: 1824 passed
ctest --test-dir build -L cpu -j 24 && ctest --test-dir build -L gpu -j 1      # cpu 137/138, gpu 171/174
```

The monitor is Strata's terminal monitor (MIT), copied in. The three C++ failures also happen on untouched Basalt
on this machine. Details, and exactly what was copied from Basalt and why, are in
[docs/EXTRACTION.md](docs/EXTRACTION.md).

## Licence

MIT. Basalt's [LICENSE](LICENSE) is kept, with the licences of the code it adapts in
[THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES). The Qwen4 weights remain under Qwen's terms.
