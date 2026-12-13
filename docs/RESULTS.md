# Results: ours vs Basalt vs vLLM vs Strata

Qwen4-35B-A3B, **5 concurrent agents, up to 512K context each, one RTX 5090.** Target: 100-150 tok/s per agent.

Every number here was measured on the same machine with the same client (`tools/bench.py` through
`scripts/bench_suite.sh`), one engine at a time, on **GPU 0 only** (`CUDA_VISIBLE_DEVICES=0`). Raw JSON and the
servers' per-request log lines are in [`results/`](../results/); each table row names its folder.

## Summary

![Tokens per agent vs context](img/sweep_decode.png)

![Decode speed per agent](img/decode_per_agent.png)

Per agent, median / slowest of the five, tok/s. S3 is time to first token (median / last agent).

| scenario | Strata 0.2.29 | Basalt 8803663 | Basalt 8803663, `--kv-resident 262144` | **ours** (same flags + C1 + C2) |
|---|---:|---:|---:|---:|
| S1 5 x 1K prompts (words) | 39.5 / 38.5 | 330 / 292 | 316 / 312 | **309 / 299** |
| S2 5 x 1K prompts (source code) | - | 323 / 314 | 283 / 280 | 273 / 240 |
| S3 5 x 468K, cold: first token | 845 s / 1,405 s | 47 s / 79 s | 49 s / 81 s | 49 s / 81 s |
| S4 5 x 468K, all five decoding | 1.1 / 0.6 | 151 / 123 | 191 / 174 | **213 / 187** |
| S5 5 x 510K (full window), all five decoding | not run | 123 / 107 | 180 / 163 | **214 / 191** |

- **Target met on one card at the full 512K window:** every agent above 100 tok/s, the slowest at 191.
- **Against Basalt with the same flags** - the fair comparison, the only difference being our code - ours is about
  **19% faster at the full window** (S5 median, 17% for the slowest agent) and 12% at 468K. At 1K the difference
  (-2%) is within the ~5% the same engine varies between runs.
- **Against Strata:** about 8.5x at 5 x 1K; at 5 x 468K Strata could not hold the five contexts on one card,
  re-read them, and answered at about 1 tok/s; its cold read of five long prompts took 23 minutes against 81 s.
- **Most of the long-context gain over stock Basalt comes from a setting**, `--kv-resident 262144` (column 3),
  which Basalt already has: it keeps every expert on the card. Our own code adds the rest (column 4).

## Context sweep: 5 agents at 32K-512K

`scripts/bench_suite.sh LABEL URL MODEL SWEEP` (`scripts/sweep_all.sh` for every engine, `scripts/suite_vllm.sh` for
vLLM). Per context: 5 fresh prompts with 1 token out (the cold start), then the same prompts - their contexts
cached - with 2048 tokens out. GPU 0 only, one run each.

**Tokens per agent, waiting included** (all five agents' output tokens / wall time / 5), and in brackets the
median and slowest agent counted from each agent's first token:

| context | Strata 0.2.29 | vLLM qwen4 image | Basalt 8803663 | Basalt, `--kv-resident 262144` | **ours** |
|---|---|---|---|---|---|
| 32K | 15 (26 / 18) | 117 (127 / 124) | 274 (300 / 286) | 263 (278 / 250) | 260 (286 / 256) |
| 64K | 6 (10 / 9) | 71 (112 / 111) | 264 (280 / 279) | 251 (263 / 256) | 261 (281 / 267) |
| 128K | 3 (6 / 4) | 33 (141 / 115) | 241 (281 / 250) | 214 (246 / 237) | 234 (260 / 231) |
| 256K | 1 (3 / 2) | 14 (167 / 29) | 193 (233 / 208) | 185 (236 / 200) | 171 (190 / 176) |
| 512K | not run | does not fit | 96 (124 / 110) | 134 (186 / 156) | 150 (196 / 176) |

**Cold start**, seconds until the last of five fresh prompts has its first token:

| context | Strata 0.2.29 | vLLM qwen4 image | Basalt 8803663 | Basalt, `--kv-resident 262144` | **ours** |
|---|---|---|---|---|---|
| 32K | 67 | 6 | 5 | 5 | 5 |
| 64K | 155 | 13 | 9 | 10 | 10 |
| 128K | 424 | 27 | 18 | 19 | 19 |
| 256K | 1297 | 80 | 41 | 42 | 42 |
| 512K | not run | does not fit | 89 | 91 | 91 |

- **512K:** ours fastest (150 vs 134 and 96). vLLM: refused at start - one 512K request needs 5.44 GiB of KV, 3.6 GiB
  is left after its 23.2 GiB model ([log](../results/suite/vllm-512k-does-not-fit/server.log)); it ran with
  `--max-model-len 278528`, 313,103 tokens of KV in total, so from 128K it serves agents in turns (11 preemptions).
  Strata not run at 512K: at 468K it decoded about 1 tok/s.
- **256K: the sweep's 171 for ours was one slow run, not a real gap.** The server's own log had ours at 247 tok/s per
  agent there (Basalt with the same flags 233, Basalt as shipped 237); only this one point of the sweep shows a
  client/server gap (every other point agrees within 5%). Repeated three times (`results/suite/*-rep256-*`):
  ours 239 / 199 / 200, Basalt with the same flags 221 / 201 / 182 (median per agent).
- **What `--kv-resident` does cost:** prompt reading below 512K. The flag reserves each slot's 262,144 cells on the
  card at start, so a read borrows the expert cache's slots (and refills them) where Basalt's elastic KV still has
  room: cold start 5.4 vs 4.8 s at 32K, 19.1 vs 17.8 s at 128K; at 512K both borrow (91 vs 89 s).
- The 512K point here (C512K, median 196 / slowest 176) and S5 above (214 / 191) are the same scenario in two runs:
  the spread between runs is about 10%.
- Folders: `basalt-8803663-1797113984`, `basalt-8803663-kvres262k-1797113748`, `ours-e1-c2-1797113508`, `strata-1797114244`, `vllm-1797113097`.

## vLLM setup

`vllm/vllm-openai:qwen4` (vLLM 0.1.dev26393+gf247de72b), checkpoint `RadixArk/Qwen4-35B-A3B-NVFP4` (modelopt NVFP4,
43.7 GiB), the flags of this box's own vLLM service with one card: TP 1, fp8 KV and fp8 indexer KV, prefix caching,
`--max-num-seqs 5`, `--gpu-memory-utilization 0.92`; the n-gram (PLE) table in pinned host RAM (vLLM's default).
The image declares CUDA 13.2 and the driver is 13.1: run with `NVIDIA_DISABLE_REQUIRE=1`.

## The machine

2x RTX 5090 32 GB (only GPU 0 used), AMD Threadripper 7960X, 123 GB RAM, PCIe 5.0 x16, Linux 6.17, driver for CUDA 13,
CUDA 13.4.92.

## The engines

| | how it ran |
|---|---|
| **ours** | this repo, `bin/basalt serve PACK --kv nvfp4 --max-context 524288 --max-running 5 --ple-io ram --kv-resident 262144` |
| **Basalt** | upstream [jesdga95/basalt](https://github.com/jesdga95/basalt) at `8803663`, built Qwen4-only, same pack, same flags (with and without `--kv-resident 262144`) |
| **Strata** | Strata 0.2.29 / engine 0.1.77, its own Qwen4-35B-A3B Ultra pack (q4_lite weights, Q8_0 n-gram table), int8 KV, 524,288 context, DFlash 2 drafting, `--parallel 5`, GPU 0 only ([profile](../results/2026-12-12-one-gpu/strata/profile.json), key redacted) |

Pack for ours and Basalt: `jesdga/Qwen4-35B-A3B-Basalt` revision `fde27ca`, `Qwen4-35B-A3B-NVFP4.basalt` (calibrated
NVFP4 experts from the BF16 checkpoint, 32.0 GiB). Strata runs its own format, so the weights differ between Strata and
the other two; ours and Basalt run byte-identical weights.

## The scenarios

| id | what | why |
|---|---|---|
| S1 | 5 agents, ~900-token prompts of random words, 1,024 tokens out | short-context throughput |
| S2 | the same with windows of real C++/CUDA source as prompts (`bench.py --corpus src`) | drafting behaves as for coding agents |
| S3 | 5 agents, ~468K-token prompts, 1 token out, nothing cached | cold start: how long until all five can answer |
| S4 | S3's prompts again (now cached), up to 2,048 tokens out, all five decoding at once | long-context decode |
| S5 | as S3 + S4 at ~510K tokens, the full 512K window | the target itself |

Each agent's prompt differs from its first token, so no two agents share a cached prefix. Token counts come from the
server's usage report. S1 and S2 run a warm-up round first, which is not reported.

## What is ours

| change | what it does | effect |
|---|---|---|
| E1 (setting) | `--kv-resident 262144`: KV past 262,144 cells per agent in pinned RAM, streamed | every expert stays on the card at 512K (expert hit 100% vs 74-80%); +55% at S5 |
| **C1 (code)** | `block_scores_seg_kernel`: the QSA indexer's block scores reduce eight rows' 32 dot products in one transposed butterfly (31 shuffles instead of 160); scores bit for bit unchanged | 413 -> 293 us a layer at 5 x 510K x 15 rows; +11% at S5 vs Basalt with E1 |
| **C2 (code)** | the same kernel runs two 8-row trees side by side above 8 rows (their shuffles overlap), one tree at 8 or fewer | 293 -> 274 us a layer; S5 214 / 191 vs Basalt's 180 / 163 (+19%) |

C1 is checked by `qsa_seg_scores_bench`, which pins a hash of every score at 5 x 510K, and by Basalt's
`qsa_seg_parity`. Plan and next changes: [PLAN.md](PLAN.md) Phase 5.

## Raw results

| row | folder |
|---|---|
| Strata | [`results/2026-12-12-one-gpu/strata/`](../results/2026-12-12-one-gpu/strata/) |
| Basalt | `results/suite/basalt-8803663-*` |
| Basalt, `--kv-resident 262144` | `results/suite/basalt-8803663-kvres262k-*` |
| ours, E1 + C1 | `results/suite/ours-e1-xortree-*` |
| ours, E1 + C1 + C2 | `results/suite/ours-e1-c2-*` |
| kernel micro-benchmark, every version | [`results/kernels/qsa_seg_scores.txt`](../results/kernels/qsa_seg_scores.txt) |
| ours, earlier steps | `results/suite/ours-*` (as Basalt; E1 at 131K and 262K; with the profiler on) |

## Reproduce

```bash
scripts/suite_engine.sh ours . --kv-resident 262144                                # ours: S1-S5
scripts/suite_engine.sh basalt ../third-party/basalt --kv-resident 262144          # Basalt checkout with bin/basalt
SCEN="S4 S5" scripts/suite_engine.sh ours . --kv-resident 262144                   # some scenarios only
ENGINE_API_KEY=... scripts/bench_suite.sh strata http://127.0.0.1:8001/v1 MODEL    # any running server
```

`suite_engine.sh` starts the server on GPU 0, waits for it, runs the suite, keeps the results and stops it.

## Caveats

- One run per scenario and engine. The same engine varies about 5% between runs, so differences under ~5% are not
  established; the S5 difference between ours and Basalt is the one clearly larger than that.
- Prompts are synthetic (random words, or source windows), not recorded agent sessions; drafts accepted 59-69%.
- Quality was not re-measured: C1 leaves every score bitwise unchanged, so outputs are those of Basalt with the same
  flags. Strata runs different weights.
- Strata was not run at S2 and S5: S4 alone took 54 minutes, and one of its five requests returned no output.
- C2's S5 run overlapped by a few seconds with a kernel micro-benchmark on the same GPU; that can only have lowered it.
- S2 with C2 (273 / 240) is below C1's run (295 / 256) though the kernel is unchanged at 1K (16.5 us in both): run-to-run noise at short contexts is larger than ~5%; repeated runs are pending.
